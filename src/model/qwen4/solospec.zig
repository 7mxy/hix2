//! NVIDIA SoloSpec two-pass speculative decoding runtime for Qwen4 (GDN + QSA + MoE).
//! Pass 1 (Draft): LoRA adapter active + bidirectional intra-block QSA attention + prediction carry.
//! Pass 2 (Verify): LoRA disabled + causal verification + carry shift + lossless greedy/stochastic accept.
//!
//! Algorithm & adapter format credited to NVIDIA Research (NVlabs/SoloSpec).

const std = @import("std");
const abi = @import("abi");
const util = @import("util");
const hal = @import("../../hal/hal.zig");
const arch_spec = @import("../../gpu/arch_spec.zig");
const arena_mod = @import("../../mem/arena.zig");
const RadixMod = @import("../../mem/radix_tree.zig");
const adapter_mod = @import("../../loader/solospec_adapter.zig");
const api = @import("../../server/openai_anthropic.zig");
const spec = @import("../../spec/spec.zig");
const types = @import("types.zig");
const forward = @import("forward.zig");
const megakernel = @import("megakernel.zig");

const q_pipe = types.q_pipe;
const q_par = types.q_par;

pub const MAX_SOLOSPEC_BLOCK: usize = adapter_mod.MAX_SOLOSPEC_BLOCK;
pub const CARRY_TOPK: usize = abi.HIX2_SOLOSPEC_CARRY_TOPK;
pub const CARRY_PARTS: usize = abi.HIX2_SOLOSPEC_CARRY_PARTS;
pub const NUM_VERIFY_BANKS: usize = abi.HIX2_QWEN4_VERIFY_BANKS;
pub const NUM_BANK_POOLS: usize = NUM_VERIFY_BANKS - 1;
pub const MIN_SNAP_BANKS: usize = @max(@as(usize, 4), NUM_VERIFY_BANKS / 2);
const SNAP_COPY_CHUNK_BYTES: usize = 256 * 1024;

comptime {
    if (@sizeOf(abi.Hix2SoloSpecLoraDownArgs) != 48) @compileError("Hix2SoloSpecLoraDownArgs size mismatch");
    if (@sizeOf(abi.Hix2SoloSpecLoraUpAddArgs) != 56) @compileError("Hix2SoloSpecLoraUpAddArgs size mismatch");
    if (@sizeOf(abi.Hix2SoloSpecCarryTpMergeArgs) != 72) @compileError("Hix2SoloSpecCarryTpMergeArgs size mismatch");
}

pub const LoraSliceDevice = struct {
    a_va: u64 = 0,
    b_va: u64 = 0,
    r: u32 = 0,
    in_dim: u32 = 0,
    out_dim: u32 = 0,
    scaling: f32 = 1.0,
    active: bool = false,
};

pub const SoloSpecLayerLora = struct {
    projs: [9]LoraSliceDevice = @splat(.{}),
    has_any: bool = false,
};

pub const SoloSpecSlotState = struct {
    last_req_id: u64 = 0,
    has_carry: bool = false,
    carry_len: usize = 0,
    carry_ids: [MAX_SOLOSPEC_BLOCK * CARRY_TOPK]u32 = @splat(0),
    carry_wts: [MAX_SOLOSPEC_BLOCK * CARRY_TOPK]f32 = @splat(0.0),
    prng_state: u64 = 0,
    prng_inited: bool = false,

    pub fn reset(self: *SoloSpecSlotState) void {
        self.last_req_id = 0;
        self.has_carry = false;
        self.carry_len = 0;
        @memset(&self.carry_ids, 0);
        @memset(&self.carry_wts, 0.0);
        self.prng_state = 0;
        self.prng_inited = false;
    }

    pub fn ensurePrng(self: *SoloSpecSlotState, seed: u64) *u64 {
        if (!self.prng_inited) {
            const mixed = util.common.splitmix64Mix(seed ^ 0x5010_5EC0_81C3_4E55);
            self.prng_state = if (mixed != 0) mixed else 0x5010_5EC0_81C3_4E55;
            self.prng_inited = true;
        }
        return &self.prng_state;
    }
};

fn sliceGdnQkvRowsF16(
    allocator: std.mem.Allocator,
    b_full: []const u16,
    r: u32,
    sh: types.Qwen4ShardingPlan,
) ![]u16 {
    const c_gdn: usize = @intCast(sh.c_gdn_local);
    const out = try allocator.alloc(u16, c_gdn * @as(usize, r));
    errdefer allocator.free(out);

    const k_loc: usize = @intCast(sh.k_dim_local);
    const v_loc: usize = @intCast(sh.v_dim_local);
    const q_off: usize = @as(usize, sh.gdn_q_row_off) * @as(usize, r);
    const k_off: usize = @as(usize, sh.gdn_k_row_off) * @as(usize, r);
    const v_off: usize = @as(usize, sh.gdn_v_row_off) * @as(usize, r);

    var cursor: usize = 0;
    const q_cnt = k_loc * @as(usize, r);
    @memcpy(out[cursor .. cursor + q_cnt], b_full[q_off .. q_off + q_cnt]);
    cursor += q_cnt;
    @memcpy(out[cursor .. cursor + q_cnt], b_full[k_off .. k_off + q_cnt]);
    cursor += q_cnt;
    const v_cnt = v_loc * @as(usize, r);
    @memcpy(out[cursor .. cursor + v_cnt], b_full[v_off .. v_off + v_cnt]);
    return out;
}

pub const SoloSpecRankRuntime = struct {
    dev_idx: u32,
    arena: arena_mod.VramArena,
    layers: []SoloSpecLayerLora,
    lora_mid: arena_mod.VramSlice,

    draft_in_ids_dev: arena_mod.VramSlice,
    draft_in_wts_dev: arena_mod.VramSlice,

    draft_logits: arena_mod.VramSlice,
    draft_preds: arena_mod.VramSlice,
    draft_preds_host: hal.GpuBuf,

    verify_final_h: arena_mod.VramSlice,
    verify_logits: arena_mod.VramSlice,
    verify_preds: arena_mod.VramSlice,
    verify_argmax_val: arena_mod.VramSlice,
    verify_argmax_idx: arena_mod.VramSlice,
    verify_tp_val: arena_mod.VramSlice,
    verify_tp_idx: arena_mod.VramSlice,
    verify_preds_host: hal.GpuBuf,

    carry_part_vals: arena_mod.VramSlice,
    carry_part_ids: arena_mod.VramSlice,
    carry_ids: arena_mod.VramSlice,
    carry_wts: arena_mod.VramSlice,
    carry_part_vals_host: ?hal.GpuBuf = null,
    carry_part_ids_host: ?hal.GpuBuf = null,
    carry_ids_host: hal.GpuBuf,
    carry_wts_host: hal.GpuBuf,

    draft_snap_pool: arena_mod.VramSlice,
    snap_pools: [NUM_BANK_POOLS]arena_mod.VramSlice,
    snap_descs_buf: hal.GpuBuf,
    snap_descs_host: []abi.Hix2BatchCopyDesc,

    pub fn init(
        allocator: std.mem.Allocator,
        device: hal.DeviceHAL,
        dev_idx: u32,
        mem_kind: hal.MemKind,
        mc: *const @import("../../loader/model_config.zig").ModelConfig,
        sh: types.Qwen4ShardingPlan,
        ref_slot: *const types.Qwen4SeqSlot,
        bundle: *const adapter_mod.AdapterBundleHost,
    ) !SoloSpecRankRuntime {
        const H: u32 = mc.hidden_size;
        const D: u32 = mc.head_dim;
        const v_loc: usize = @intCast(sh.vocab_local);
        const num_layers: usize = @intCast(mc.num_hidden_layers);

        var fixed_snap_stride: usize = 0;
        var max_snap_descs: usize = 0;
        const fixed_groups = [_][]const arena_mod.VramSlice{
            ref_slot.ple_conv_state,
            ref_slot.gdn_conv_state,
            ref_slot.gdn_rec_state,
            ref_slot.qsa_idx_k_ring,
        };
        for (fixed_groups) |arr| {
            for (arr) |s| {
                if (s.size > 0) {
                    max_snap_descs += (s.size + SNAP_COPY_CHUNK_BYTES - 1) / SNAP_COPY_CHUNK_BYTES;
                }
                fixed_snap_stride += std.mem.alignForward(usize, s.size, 256);
            }
        }

        // Compute VRAM budget cleanly for LoRA weights + scratch + verify + draft + snapshots.
        var lora_vram: usize = 4096;
        for (bundle.pairs) |p| {
            if (p.layer_idx >= num_layers) continue;
            const dims = adapter_mod.slicedLoraDims(p.proj, p.in_features, p.out_features, H, D, sh) catch continue;
            lora_vram += std.mem.alignForward(usize, @as(usize, p.r) * dims.in_dim * 2, 256) + 256;
            lora_vram += std.mem.alignForward(usize, @as(usize, dims.out_dim) * p.r * 2, 256) + 256;
        }
        const block_cap: usize = @max(@as(usize, 2), @min(@as(usize, bundle.cfg.block_size), MAX_SOLOSPEC_BLOCK));
        const runtime_scratch = adapter_mod.computeSoloSpecRuntimeScratchBytesForBlock(
            block_cap,
            bundle.cfg.r,
            H,
            v_loc,
            fixed_snap_stride,
            1 + NUM_BANK_POOLS,
        );
        const total_vram = lora_vram + runtime_scratch;

        var arena = try arena_mod.VramArena.init(device, dev_idx, total_vram, mem_kind);
        errdefer arena.deinit(device);

        const layers = try allocator.alloc(SoloSpecLayerLora, num_layers);
        errdefer allocator.free(layers);
        for (layers) |*ll| ll.* = .{};

        for (bundle.pairs) |p| {
            if (p.layer_idx >= num_layers) continue;
            const dims = adapter_mod.slicedLoraDims(p.proj, p.in_features, p.out_features, H, D, sh) catch |err| switch (err) {
                error.ShapeMismatch => return error.SoloSpecAdapterShapeMismatch,
            };
            const a_slice_host = try sliceAForRank(allocator, p, sh, dims.in_dim);
            defer if (a_slice_host.owned) allocator.free(a_slice_host.data);
            const b_slice_host = try sliceBForRank(allocator, p, sh, dims.out_dim);
            defer if (b_slice_host.owned) allocator.free(b_slice_host.data);

            const a_dev = try arena.alloc(@max(a_slice_host.data.len * 2, 64), 256);
            try arena.copyIn(device, a_dev, std.mem.sliceAsBytes(a_slice_host.data));
            const b_dev = try arena.alloc(@max(b_slice_host.data.len * 2, 64), 256);
            try arena.copyIn(device, b_dev, std.mem.sliceAsBytes(b_slice_host.data));

            const pi = @backingInt(p.proj);
            layers[p.layer_idx].projs[pi] = .{
                .a_va = a_dev.va,
                .b_va = b_dev.va,
                .r = p.r,
                .in_dim = dims.in_dim,
                .out_dim = dims.out_dim,
                .scaling = bundle.cfg.scaling,
                .active = true,
            };
            layers[p.layer_idx].has_any = true;
        }

        const sz_mid = block_cap * @as(usize, bundle.cfg.r) * 2 + 256;
        const sz_in_ids = block_cap * CARRY_TOPK * 4 + 256;
        const sz_in_wts = block_cap * CARRY_TOPK * 4 + 256;
        const sz_vfh = block_cap * @as(usize, H) * 2 + 256;
        const sz_logits = block_cap * v_loc * 4 + 256;
        const sz_preds = block_cap * 4 + 256;
        const sz_argmax = block_cap * 64 * 4 + 256;
        const sz_cpart = block_cap * CARRY_PARTS * CARRY_TOPK * 4 + 256;
        const sz_cvec = block_cap * CARRY_TOPK * 4 + 256;
        const lora_mid = try arena.alloc(sz_mid, 256);
        const draft_in_ids_dev = try arena.alloc(sz_in_ids, 256);
        const draft_in_wts_dev = try arena.alloc(sz_in_wts, 256);
        const draft_logits = try arena.alloc(sz_logits, 256);
        const draft_preds = try arena.alloc(sz_preds, 256);
        const verify_final_h = try arena.alloc(sz_vfh, 256);
        const verify_logits = try arena.alloc(sz_logits, 256);
        const verify_preds = try arena.alloc(sz_preds, 256);
        const verify_argmax_val = try arena.alloc(sz_argmax, 256);
        const verify_argmax_idx = try arena.alloc(sz_argmax, 256);
        const verify_tp_val = try arena.alloc(sz_preds, 256);
        const verify_tp_idx = try arena.alloc(sz_preds, 256);
        const carry_part_vals = try arena.alloc(sz_cpart, 256);
        const carry_part_ids = try arena.alloc(sz_cpart, 256);
        const carry_ids = try arena.alloc(sz_cvec, 256);
        const carry_wts = try arena.alloc(sz_cvec, 256);
        const draft_snap_pool = try arena.alloc(@max(fixed_snap_stride, 64), 256);
        var snap_pools: [NUM_BANK_POOLS]arena_mod.VramSlice = undefined;
        for (0..NUM_BANK_POOLS) |bi| {
            snap_pools[bi] = try arena.alloc(@max(fixed_snap_stride, 64), 256);
        }

        const draft_preds_host = try device.allocMem(dev_idx, 4096, .host_pinned);
        errdefer device.freeMem(draft_preds_host);
        const verify_preds_host = try device.allocMem(dev_idx, 4096, .host_pinned);
        errdefer device.freeMem(verify_preds_host);
        const carry_ids_host = try device.allocMem(dev_idx, 4096, .host_pinned);
        errdefer device.freeMem(carry_ids_host);
        const carry_wts_host = try device.allocMem(dev_idx, 4096, .host_pinned);
        errdefer device.freeMem(carry_wts_host);

        const need_part_host = true;
        const carry_part_vals_host = if (need_part_host) (device.allocMem(dev_idx, std.mem.alignForward(usize, sz_cpart, 4096), .host_pinned) catch null) else null;
        errdefer if (carry_part_vals_host) |b| device.freeMem(b);
        const carry_part_ids_host = if (need_part_host) (device.allocMem(dev_idx, std.mem.alignForward(usize, sz_cpart, 4096), .host_pinned) catch null) else null;
        errdefer if (carry_part_ids_host) |b| device.freeMem(b);

        const desc_alloc_bytes = @max(@as(usize, 256), max_snap_descs * @sizeOf(abi.Hix2BatchCopyDesc));
        const snap_descs_buf = try device.allocMem(dev_idx, desc_alloc_bytes, mem_kind);
        errdefer device.freeMem(snap_descs_buf);
        const snap_descs_host = try allocator.alloc(abi.Hix2BatchCopyDesc, @max(@as(usize, 1), max_snap_descs));

        return .{
            .dev_idx = dev_idx,
            .arena = arena,
            .layers = layers,
            .lora_mid = lora_mid,
            .draft_in_ids_dev = draft_in_ids_dev,
            .draft_in_wts_dev = draft_in_wts_dev,
            .draft_logits = draft_logits,
            .draft_preds = draft_preds,
            .draft_preds_host = draft_preds_host,
            .verify_final_h = verify_final_h,
            .verify_logits = verify_logits,
            .verify_preds = verify_preds,
            .verify_argmax_val = verify_argmax_val,
            .verify_argmax_idx = verify_argmax_idx,
            .verify_tp_val = verify_tp_val,
            .verify_tp_idx = verify_tp_idx,
            .verify_preds_host = verify_preds_host,
            .carry_part_vals = carry_part_vals,
            .carry_part_ids = carry_part_ids,
            .carry_ids = carry_ids,
            .carry_wts = carry_wts,
            .carry_part_vals_host = carry_part_vals_host,
            .carry_part_ids_host = carry_part_ids_host,
            .carry_ids_host = carry_ids_host,
            .carry_wts_host = carry_wts_host,
            .draft_snap_pool = draft_snap_pool,
            .snap_pools = snap_pools,
            .snap_descs_buf = snap_descs_buf,
            .snap_descs_host = snap_descs_host,
        };
    }

    pub fn deinit(self: *SoloSpecRankRuntime, allocator: std.mem.Allocator, device: hal.DeviceHAL) void {
        device.freeMem(self.draft_preds_host);
        device.freeMem(self.verify_preds_host);
        device.freeMem(self.carry_ids_host);
        device.freeMem(self.carry_wts_host);
        if (self.carry_part_vals_host) |b| device.freeMem(b);
        if (self.carry_part_ids_host) |b| device.freeMem(b);
        device.freeMem(self.snap_descs_buf);
        allocator.free(self.snap_descs_host);
        allocator.free(self.layers);
        self.arena.deinit(device);
    }

    pub fn submitPoolStateCopy(
        self: *SoloSpecRankRuntime,
        device: hal.DeviceHAL,
        q: hal.QueueHandle,
        batch_copy_u32: hal.KernelDesc,
        sl: *const types.Qwen4SeqSlot,
        pool_va: u64,
        is_save: bool,
        opts: hal.DispatchOpts,
    ) !void {
        var n_descs: usize = 0;
        var off: usize = 0;
        const fixed_groups = [_][]const arena_mod.VramSlice{
            sl.ple_conv_state,
            sl.gdn_conv_state,
            sl.gdn_rec_state,
            sl.qsa_idx_k_ring,
        };
        for (fixed_groups) |arr| {
            for (arr) |s| {
                if (s.size > 0) {
                    const snap_va = pool_va + off;
                    var chunk_off: usize = 0;
                    while (chunk_off < s.size) {
                        const chunk_bytes = @min(SNAP_COPY_CHUNK_BYTES, s.size - chunk_off);
                        self.snap_descs_host[n_descs] = .{
                            .src_va = (if (is_save) s.va else snap_va) + chunk_off,
                            .dst_va = (if (is_save) snap_va else s.va) + chunk_off,
                            .count_u32 = @intCast(chunk_bytes / 4),
                            .pad = 0,
                        };
                        n_descs += 1;
                        chunk_off += chunk_bytes;
                    }
                }
                off += std.mem.alignForward(usize, s.size, 256);
            }
        }
        if (n_descs == 0) return;
        const bytes = n_descs * @sizeOf(abi.Hix2BatchCopyDesc);
        if (self.snap_descs_buf.host_ptr) |hp| {
            @memcpy(hp[0..bytes], std.mem.sliceAsBytes(self.snap_descs_host[0..n_descs]));
            if (comptime @import("builtin").cpu.arch == .x86_64) asm volatile ("sfence" ::: .{ .memory = true }) else if (comptime @import("builtin").cpu.arch == .aarch64) asm volatile ("dmb ishst" ::: .{ .memory = true });
        } else {
            try device.copyH2D(self.snap_descs_buf, 0, std.mem.sliceAsBytes(self.snap_descs_host[0..n_descs]));
        }
        const args = abi.Hix2BatchCopyArgs{
            .descs_va = self.snap_descs_buf.va,
            .num_descs = @intCast(n_descs),
            .pad = 0,
        };
        try device.submitKernelEx(q, batch_copy_u32, .{ @intCast(n_descs), 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&args), null, opts);
    }

    pub fn submitBankStateCopy(
        self: *SoloSpecRankRuntime,
        device: hal.DeviceHAL,
        q: hal.QueueHandle,
        batch_copy_u32: hal.KernelDesc,
        sl: *const types.Qwen4SeqSlot,
        bank: u8,
        is_save: bool,
        opts: hal.DispatchOpts,
    ) !void {
        if (bank == 0 or bank > NUM_BANK_POOLS) return;
        try self.submitPoolStateCopy(device, q, batch_copy_u32, sl, self.snap_pools[bank - 1].va, is_save, opts);
    }
};

const SliceView = struct { data: []const u16, owned: bool };

fn sliceAForRank(
    allocator: std.mem.Allocator,
    p: adapter_mod.LoraMatrixPairHost,
    sh: types.Qwen4ShardingPlan,
    in_dim: u32,
) !SliceView {
    switch (p.proj) {
        .o_proj => {
            if (in_dim == p.in_features and sh.qsa_o_k_lo == 0) return .{ .data = p.a_f16, .owned = false };
            return .{
                .data = try adapter_mod.sliceColsF16(allocator, p.a_f16, p.r, p.in_features, sh.qsa_o_k_lo, in_dim),
                .owned = true,
            };
        },
        .out_proj => {
            if (in_dim == p.in_features and sh.gdn_out_k_lo == 0) return .{ .data = p.a_f16, .owned = false };
            return .{
                .data = try adapter_mod.sliceColsF16(allocator, p.a_f16, p.r, p.in_features, sh.gdn_out_k_lo, in_dim),
                .owned = true,
            };
        },
        else => return .{ .data = p.a_f16, .owned = false },
    }
}

fn sliceBForRank(
    allocator: std.mem.Allocator,
    p: adapter_mod.LoraMatrixPairHost,
    sh: types.Qwen4ShardingPlan,
    out_dim: u32,
) !SliceView {
    switch (p.proj) {
        .q_proj => {
            if (out_dim == p.out_features and sh.qsa_q_row_off == 0) return .{ .data = p.b_f16, .owned = false };
            return .{ .data = try adapter_mod.sliceRowsF16(allocator, p.b_f16, p.r, sh.qsa_q_row_off, out_dim), .owned = true };
        },
        .k_proj, .v_proj => {
            const row_off = sh.qsa_kv_row_off;
            if (out_dim == p.out_features and row_off == 0) return .{ .data = p.b_f16, .owned = false };
            return .{ .data = try adapter_mod.sliceRowsF16(allocator, p.b_f16, p.r, row_off, out_dim), .owned = true };
        },
        .in_proj_qkv => {
            if (out_dim == p.out_features and sh.gdn_q_row_off == 0) return .{ .data = p.b_f16, .owned = false };
            return .{ .data = try sliceGdnQkvRowsF16(allocator, p.b_f16, p.r, sh), .owned = true };
        },
        .in_proj_z => {
            if (out_dim == p.out_features and sh.gdn_z_row_off == 0) return .{ .data = p.b_f16, .owned = false };
            return .{ .data = try adapter_mod.sliceRowsF16(allocator, p.b_f16, p.r, sh.gdn_z_row_off, out_dim), .owned = true };
        },
        .in_proj_a, .in_proj_b => {
            if (out_dim == p.out_features and sh.gdn_hv_lo == 0) return .{ .data = p.b_f16, .owned = false };
            return .{ .data = try adapter_mod.sliceRowsF16(allocator, p.b_f16, p.r, sh.gdn_hv_lo, out_dim), .owned = true };
        },
        .o_proj, .out_proj => return .{ .data = p.b_f16, .owned = false },
    }
}

pub const SoloSpecRuntime = struct {
    allocator: std.mem.Allocator,
    cfg: adapter_mod.AdapterConfig,
    mask_token_id: u32,
    ranks: []SoloSpecRankRuntime,
    slots: []SoloSpecSlotState,
    verify_scratch: spec.VerifyScratch = .{},
    draft_logits_host: []f32 = &.{},
    target_logits_host: []f32 = &.{},
    active_bank_slot: ?usize = null,
    active_bank: u8 = 0,

    pub fn init(
        allocator: std.mem.Allocator,
        io: std.Io,
        engine: anytype,
        adapter_dir: []const u8,
        cli_mask_token_id: ?u32,
    ) !SoloSpecRuntime {
        var bundle = try adapter_mod.loadAdapterDir(allocator, io, adapter_dir);
        defer bundle.deinit();

        const mc = &engine.w.mc;
        const mask_tok_id: u32 = bundle.cfg.mask_token_id orelse cli_mask_token_id orelse blk: {
            // Default Qwen3.5/3.6/3.8 <|fim_pad|> ID when config/tokenizer omitted.
            if (mc.vocab_size > 248077) break :blk 248077;
            return error.MissingSoloSpecMaskTokenId;
        };
        if (mask_tok_id >= mc.vocab_size) return error.InvalidSoloSpecMaskTokenId;
        bundle.cfg.mask_token_id = mask_tok_id;

        const w: usize = @intCast(engine.tp_world);
        const ranks = try allocator.alloc(SoloSpecRankRuntime, w);
        errdefer allocator.free(ranks);
        var inited: usize = 0;
        errdefer for (ranks[0..inited]) |*rr| rr.deinit(allocator, engine.device);

        for (0..w) |r| {
            const rk = engine.rankAt(r);
            ranks[r] = try SoloSpecRankRuntime.init(
                allocator,
                engine.device,
                rk.dev_idx,
                engine.weightsMemKind(),
                mc,
                rk.w.sh,
                &rk.slots[0],
                &bundle,
            );
            inited = r + 1;
        }

        const n_slots = @max(@as(usize, 1), engine.slots.len);
        const slots = try allocator.alloc(SoloSpecSlotState, n_slots);
        errdefer allocator.free(slots);
        for (slots) |*sl| sl.* = .{};

        return .{
            .allocator = allocator,
            .cfg = bundle.cfg,
            .mask_token_id = mask_tok_id,
            .ranks = ranks,
            .slots = slots,
        };
    }

    pub fn deinit(self: *SoloSpecRuntime, device: hal.DeviceHAL) void {
        if (self.draft_logits_host.len > 0) self.allocator.free(self.draft_logits_host);
        if (self.target_logits_host.len > 0) self.allocator.free(self.target_logits_host);
        self.verify_scratch.deinit(self.allocator);
        for (self.ranks) |*rr| rr.deinit(self.allocator, device);
        self.allocator.free(self.ranks);
        self.allocator.free(self.slots);
    }

    pub fn resetSlot(self: *SoloSpecRuntime, slot_idx: usize) void {
        if (slot_idx < self.slots.len) self.slots[slot_idx].reset();
        if (self.active_bank_slot) |abs| {
            if (abs == slot_idx) {
                self.active_bank_slot = null;
                self.active_bank = 0;
            }
        }
    }

    pub fn syncSlotBankToLive(self: *SoloSpecRuntime, engine: anytype, slot_idx: usize) !void {
        const abs = self.active_bank_slot orelse return;
        if (abs != slot_idx) return;
        const bank = self.active_bank;
        if (bank == 0) {
            self.active_bank_slot = null;
            self.active_bank = 0;
            return;
        }

        const w: usize = @intCast(engine.tp_world);
        var barriers_submitted: usize = 0;
        errdefer {
            for (0..barriers_submitted) |r| {
                const rk = engine.rankAt(r);
                engine.device.waitSignal(rk.q, rk.sig, 10_000_000_000) catch {};
            }
        }
        for (0..w) |r| {
            const rk = engine.rankAt(r);
            try self.ranks[r].submitBankStateCopy(engine.device, rk.q, rk.k.batch_copy_u32, &rk.slots[slot_idx], bank, false, q_pipe);
            try engine.device.submitBarrier(rk.q, &.{}, rk.sig);
            barriers_submitted = r + 1;
        }
        for (0..w) |r| {
            const rk = engine.rankAt(r);
            try engine.device.waitSignal(rk.q, rk.sig, 10_000_000_000);
        }
        self.active_bank_slot = null;
        self.active_bank = 0;
    }

    pub fn syncAllDirtyBankToLive(self: *SoloSpecRuntime, engine: anytype) !void {
        const abs = self.active_bank_slot orelse return;
        try self.syncSlotBankToLive(engine, abs);
    }

    fn ensureStochasticHostBuffers(self: *SoloSpecRuntime, vocab_size: usize) !void {
        const need = MAX_SOLOSPEC_BLOCK * vocab_size;
        if (self.draft_logits_host.len < need) {
            if (self.draft_logits_host.len > 0) self.allocator.free(self.draft_logits_host);
            self.draft_logits_host = try self.allocator.alloc(f32, need);
        }
        if (self.target_logits_host.len < need) {
            if (self.target_logits_host.len > 0) self.allocator.free(self.target_logits_host);
            self.target_logits_host = try self.allocator.alloc(f32, need);
        }
    }

    fn copyRankLogitsToHost(self: *const SoloSpecRuntime, engine: anytype, out: []f32, m_tokens: usize, is_draft: bool) !void {
        const w: usize = @intCast(engine.tp_world);
        const vocab_size: usize = engine.w.mc.vocab_size;
        std.debug.assert(out.len >= m_tokens * vocab_size);

        if (w == 1) {
            const rr0 = &self.ranks[0];
            const src = if (is_draft) rr0.draft_logits else rr0.verify_logits;
            try rr0.arena.copyOut(engine.device, std.mem.sliceAsBytes(out[0 .. m_tokens * vocab_size]), .{
                .va = src.va,
                .offset = src.offset,
                .size = m_tokens * vocab_size * 4,
            });
            return;
        }

        const max_v_loc = blk: {
            var mv: usize = 0;
            for (0..w) |r| mv = @max(mv, engine.rankAt(r).w.sh.vocab_local);
            break :blk mv;
        };
        const stage = try self.allocator.alloc(f32, m_tokens * max_v_loc);
        defer self.allocator.free(stage);
        for (0..w) |r| {
            const rk = engine.rankAt(r);
            const rr = &self.ranks[r];
            const v_loc: usize = rk.w.sh.vocab_local;
            const v_start: usize = rk.w.sh.vocab_start;
            const src = if (is_draft) rr.draft_logits else rr.verify_logits;
            try rr.arena.copyOut(engine.device, std.mem.sliceAsBytes(stage[0 .. m_tokens * v_loc]), .{
                .va = src.va,
                .offset = src.offset,
                .size = m_tokens * v_loc * 4,
            });
            for (0..m_tokens) |row| {
                const s_row = stage[row * v_loc ..][0..v_loc];
                const d_row = out[row * vocab_size + v_start ..][0..v_loc];
                @memcpy(d_row, s_row);
            }
        }
    }

    pub fn submitLoraForProj(
        self: *const SoloSpecRuntime,
        rk: anytype,
        r_idx: usize,
        layer_idx: usize,
        proj: adapter_mod.ProjectionKind,
        x_va: u64,
        x_stride: u32,
        y_va: u64,
        y_stride: u32,
        m_tokens: u32,
        device: hal.DeviceHAL,
        opts: hal.DispatchOpts,
    ) !bool {
        const rr = &self.ranks[r_idx];
        if (layer_idx >= rr.layers.len) return false;
        const sl = rr.layers[layer_idx].projs[@backingInt(proj)];
        if (!sl.active or m_tokens == 0) return false;

        const row_start: u32 = if (self.cfg.lora_off_at_seed) 1 else 0;
        const arch = arch_spec.specForGfxTarget(device.gfxTarget(rk.dev_idx));
        // Must match HIX2_RDNA3 in kernels/hip/common/hix2_rdna.h (gfx1100..gfx1103).
        const use_wmma_tile = (arch.id == .gfx1100 or arch.id == .gfx1101) and arch.has_wmma_f16;
        const tile_m: u32 = if (use_wmma_tile) @intCast(arch.wmma_mnk.m) else 8;
        const n_per_cta: u32 = if (use_wmma_tile) @as(u32, @intCast(arch.wmma_mnk.n)) * 4 else 4;
        const grid_y: u32 = (m_tokens + tile_m - 1) / tile_m;
        const down_args = abi.Hix2SoloSpecLoraDownArgs{
            .x_va = x_va,
            .lora_a_va = sl.a_va,
            .out_mid_va = rr.lora_mid.va,
            .m_tokens = m_tokens,
            .row_start = row_start,
            .in_dim = sl.in_dim,
            .rank = sl.r,
            .x_stride = x_stride,
            .row_end = 0,
        };
        try device.submitKernelEx(
            rk.q,
            rk.k.solospec.lora_down,
            .{ (sl.r + n_per_cta - 1) / n_per_cta, grid_y, 1 },
            .{ 128, 1, 1 },
            0,
            std.mem.asBytes(&down_args),
            null,
            opts,
        );

        const up_args = abi.Hix2SoloSpecLoraUpAddArgs{
            .mid_va = rr.lora_mid.va,
            .lora_b_va = sl.b_va,
            .y_va = y_va,
            .m_tokens = m_tokens,
            .row_start = row_start,
            .out_dim = sl.out_dim,
            .rank = sl.r,
            .y_stride = y_stride,
            .y_row_off = 0,
            .scale = sl.scaling,
            .row_end = 0,
        };
        try device.submitKernelEx(
            rk.q,
            rk.k.solospec.lora_up_add,
            .{ (sl.out_dim + n_per_cta - 1) / n_per_cta, grid_y, 1 },
            .{ 128, 1, 1 },
            0,
            std.mem.asBytes(&up_args),
            null,
            q_pipe,
        );
        return true;
    }

    pub fn layerHasLoraProj(self: *const SoloSpecRuntime, layer_idx: usize, proj: adapter_mod.ProjectionKind) bool {
        if (self.ranks.len == 0 or layer_idx >= self.ranks[0].layers.len) return false;
        return self.ranks[0].layers[layer_idx].projs[@backingInt(proj)].active;
    }

    fn uploadDraftInputs(
        self: *SoloSpecRuntime,
        engine: anytype,
        ids: *const [MAX_SOLOSPEC_BLOCK * CARRY_TOPK]u32,
        wts: *const [MAX_SOLOSPEC_BLOCK * CARRY_TOPK]f32,
        block_w: usize,
    ) !void {
        const w: usize = @intCast(engine.tp_world);
        const bytes = block_w * CARRY_TOPK * 4;
        for (0..w) |r| {
            const rr = &self.ranks[r];
            try rr.arena.copyIn(engine.device, rr.draft_in_ids_dev, std.mem.sliceAsBytes(ids)[0..bytes]);
            try rr.arena.copyIn(engine.device, rr.draft_in_wts_dev, std.mem.sliceAsBytes(wts)[0..bytes]);
        }
    }

    pub fn runDecodeSpecStep(
        self: *SoloSpecRuntime,
        engine: anytype,
        sl: *types.Qwen4SeqSlot,
    ) !bool {
        const ss = &self.slots[sl.slot_idx];
        if (ss.last_req_id != sl.req_id) {
            ss.reset();
            ss.last_req_id = sl.req_id;
        }

        const rem_toks: usize = sl.sampling.max_tokens -| sl.generated_count;
        const rem_seq: usize = engine.cfg.max_seq_len -| (sl.history.items.len + 1);
        const max_room: usize = @min(rem_toks, rem_seq);
        const mc = &engine.w.mc;
        var min_nv: usize = std.math.maxInt(usize);
        if (engine.w.expert_pager) |*ep0| {
            for (0..engine.w.layers.len) |l| {
                min_nv = @min(min_nv, ep0.layerVramSlots(l));
            }
        }
        // Under strict zero-eager split graphs, size the block for Pass 2 Verify's exact full
        // top_k so every layer stays .all_resident without triggering eager multi-wave fallback.
        const clamp_lossy_topk: u32 = if (engine.cfg.enforce_zero_eager_decode) 0 else engine.cfg.solospec_lossy_topk;
        const block_w: usize = adapter_mod.clampBlockSize(
            self.cfg.block_size,
            max_room,
            @as(usize, engine.cfg.max_chunk),
            sl.processed_pos + 1,
            engine.w.expert_pager != null,
            min_nv,
            mc.activeMoeTopk(),
            clamp_lossy_topk,
        );
        if (block_w < 2 or sl.processed_pos + block_w + 1 >= engine.cfg.max_seq_len) return false;
        const snap_sched = adapter_mod.StrideBankSchedule.plan(block_w, MIN_SNAP_BANKS, NUM_VERIFY_BANKS);

        const k_draft: usize = block_w - 1;
        const w: usize = @intCast(engine.tp_world);
        const vocab_size: usize = @intCast(mc.vocab_size);
        const is_stoch = (sl.sampling.temperature > 0.0);
        const topk: usize = @min(@as(usize, self.cfg.carry_topk), CARRY_TOPK);
        const req_rng = ss.ensurePrng(sl.sampling.seed);
        if (is_stoch) try self.ensureStochasticHostBuffers(vocab_size);

        try engine.drainInflightPrefill();
        const pos_before = sl.processed_pos;
        const anchor_tok = sl.history.items[sl.history.items.len - 1];

        if (engine.kv_pager) |_| {
            const cur_blks = (pos_before + RadixMod.BLOCK_SIZE - 1) / RadixMod.BLOCK_SIZE;
            const end_blks = (pos_before + block_w + RadixMod.BLOCK_SIZE - 1) / RadixMod.BLOCK_SIZE;
            const need = end_blks -| cur_blks;
            if (need > 0) {
                const ok = try engine.ensureKvBudgetForSlot(need, sl.slot_idx);
                if (!ok) return false;
            }
            try engine.ensureRangeAllRanks(sl.slot_idx, pos_before, block_w);
        }

        // Prepare soft embedding inputs [anchor_tok, carried tail | masks...]
        var in_ids: [MAX_SOLOSPEC_BLOCK * CARRY_TOPK]u32 = undefined;
        var in_wts: [MAX_SOLOSPEC_BLOCK * CARRY_TOPK]f32 = undefined;
        prepareDraftInputs(
            anchor_tok,
            self.mask_token_id,
            block_w,
            if (ss.has_carry) ss.carry_len else 0,
            &ss.carry_ids,
            &ss.carry_wts,
            &in_ids,
            &in_wts,
        );
        try self.uploadDraftInputs(engine, &in_ids, &in_wts, block_w);

        // Sync any dirty banked verify state to live slot before saving pre-draft snapshot.
        try self.syncSlotBankToLive(engine, sl.slot_idx);
        for (0..w) |r| {
            const rk = engine.rankAt(r);
            const rr = &self.ranks[r];
            try rr.submitPoolStateCopy(engine.device, rk.q, rk.k.batch_copy_u32, &rk.slots[sl.slot_idx], rr.draft_snap_pool.va, true, q_pipe);
        }

        // Temporarily populate dummy/carry tokens so history matches block_w during Draft+Verify.
        const orig_hist_len = sl.history.items.len;
        var dummy_draft_pad: [MAX_SOLOSPEC_BLOCK]u32 = undefined;
        @memset(dummy_draft_pad[0..k_draft], self.mask_token_id);
        try sl.history.appendSlice(engine.allocator, dummy_draft_pad[0..k_draft]);
        errdefer sl.history.items.len = orig_hist_len;

        var ver_in: [MAX_SOLOSPEC_BLOCK]u32 = undefined;
        ver_in[0] = anchor_tok;
        @memcpy(ver_in[1..block_w], dummy_draft_pad[0..k_draft]);

        // --- PASS 1: Draft (SoloSpec LoRA ON + Bidirectional QSA attention) ---
        var d_final_h_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
        var d_logits_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
        var d_preds_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
        var d_ap_val_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
        var d_ap_idx_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
        var d_tp_val_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
        var d_tp_idx_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
        var d_cpart_v_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
        var d_cpart_i_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
        for (0..w) |r| {
            const rr = &self.ranks[r];
            d_final_h_vas[r] = rr.verify_final_h.va;
            d_logits_vas[r] = rr.draft_logits.va;
            d_preds_vas[r] = if (r == 0) rr.draft_preds_host.va else rr.draft_preds.va;
            d_ap_val_vas[r] = rr.verify_argmax_val.va;
            d_ap_idx_vas[r] = rr.verify_argmax_idx.va;
            d_tp_val_vas[r] = rr.verify_tp_val.va;
            d_tp_idx_vas[r] = rr.verify_tp_idx.va;
            d_cpart_v_vas[r] = rr.carry_part_vals.va;
            d_cpart_i_vas[r] = rr.carry_part_ids.va;
        }

        engine.batch_items[0] = .{
            .sl = sl,
            .tokens = ver_in[0..block_w],
            .pos_start = @intCast(pos_before),
            .do_sample = false,
            .sampling = sl.sampling,
        };
        {
            engine.solospec_draft_active = true;
            defer engine.solospec_draft_active = false;
            try forward.forwardBatchVerify(engine, engine.batch_items[0..1], .{
                .final_h_vas = d_final_h_vas,
                .logits_vas = d_logits_vas,
                .preds_vas = d_preds_vas,
                .argmax_part_val_vas = d_ap_val_vas,
                .argmax_part_idx_vas = d_ap_idx_vas,
                .tp_val_vas = d_tp_val_vas,
                .tp_idx_vas = d_tp_idx_vas,
                .need_full_logits = is_stoch,
                .solospec_bidir = true,
                .solospec_mask_token_id = self.mask_token_id,
                .solospec_carry_topk = 1,
                .solospec_carry_part_vals_vas = if (!is_stoch) d_cpart_v_vas else @splat(0),
                .solospec_carry_part_ids_vas = if (!is_stoch) d_cpart_i_vas else @splat(0),
            });
        }

        const need_p2p_draft = block_w * CARRY_PARTS * 1 * 8;
        const need_p2p_verify = block_w * CARRY_PARTS * topk * 8;
        const use_gpu_tp_carry_draft: bool = (w > 1) and blk_tpd: {
            if (engine.tp_group) |*tpg| break :blk_tpd (need_p2p_draft <= tpg.max_bytes);
            break :blk_tpd false;
        };
        const use_gpu_tp_carry_verify: bool = (w > 1) and blk_tpv: {
            if (engine.tp_group) |*tpg| break :blk_tpv (need_p2p_verify <= tpg.max_bytes);
            break :blk_tpv false;
        };

        var draft_toks: [MAX_SOLOSPEC_BLOCK]u32 = @splat(0);
        if (!is_stoch) {
            if (comptime @import("builtin").cpu.arch == .x86_64) asm volatile ("lfence" ::: .{ .memory = true }) else if (comptime @import("builtin").cpu.arch == .aarch64) asm volatile ("dmb ishld" ::: .{ .memory = true });
            const draft_tp_mode = try resolveTpCarryMode(
                w,
                use_gpu_tp_carry_draft,
                if (engine.tp_group) |*tpg| tpg else null,
            );
            switch (draft_tp_mode) {
                .use_gpu_outputs => {
                    const p_ptr: [*]const u32 = @ptrCast(@alignCast(self.ranks[0].draft_preds_host.host_ptr.?));
                    for (0..k_draft) |di| {
                        draft_toks[di] = p_ptr[1 + di];
                    }
                },
                .host_merge => {
                    var all_preds: [MAX_SOLOSPEC_BLOCK]u32 = @splat(0);
                    try self.mergeTpPartArgmax(engine, block_w, 1, &all_preds, null, null);
                    for (0..k_draft) |di| {
                        draft_toks[di] = all_preds[1 + di];
                    }
                },
            }
        } else {
            const d_logits = self.draft_logits_host[0 .. block_w * vocab_size];
            try self.copyRankLogitsToHost(engine, d_logits, block_w, true);
            for (0..k_draft) |di| {
                const row = d_logits[(1 + di) * vocab_size ..][0..vocab_size];
                draft_toks[di] = try sampleDraftRowExcludingMask(
                    engine.allocator,
                    &self.verify_scratch,
                    row,
                    mc.final_logit_softcapping,
                    @floatCast(sl.sampling.temperature),
                    sl.sampling.top_k,
                    @floatCast(sl.sampling.top_p),
                    self.mask_token_id,
                    req_rng,
                );
            }
        }

        // Restore live slot state cleanly to pre-draft `pos_before` before Pass 2 Verify.
        for (0..w) |r| {
            const rk = engine.rankAt(r);
            const rr = &self.ranks[r];
            try rr.submitPoolStateCopy(engine.device, rk.q, rk.k.batch_copy_u32, &rk.slots[sl.slot_idx], rr.draft_snap_pool.va, false, q_pipe);
        }

        // Update proposal & history for Pass 2 Verify.
        @memcpy(ver_in[1..block_w], draft_toks[0..k_draft]);
        @memcpy(sl.history.items[orig_hist_len .. orig_hist_len + k_draft], draft_toks[0..k_draft]);

        // --- PASS 2: Verify (LoRA OFF + Causal attention) ---
        const use_banked_verify: bool = (block_w <= NUM_VERIFY_BANKS and
            engine.w.expert_pager == null and
            engine.qsa_ws == null and
            sl.mrope_pos.len == 0 and
            sl.vis_emb.len == 0 and
            sl.rope_delta == 0 and
            (engine.w.num_ple_layers == 0 or (mc.ple_conv_kernel_size -| 1) * @max(@as(u32, 1), mc.ngram_size) <= 16) and
            mc.indexer_compress_ratio <= 16);

        var base_bank: u8 = 0;
        var snap_pool_vas: [abi.HIX2_TP_MAX_WORLD][7]u64 = @splat(@splat(0));
        if (use_banked_verify) {
            self.active_bank_slot = sl.slot_idx;
            base_bank = self.active_bank;
            for (0..w) |r| {
                const rr = &self.ranks[r];
                for (0..NUM_BANK_POOLS) |bi| {
                    snap_pool_vas[r][bi] = rr.snap_pools[bi].va;
                }
            }
        }

        var v_final_h_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
        var v_logits_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
        var v_preds_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
        var v_ap_val_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
        var v_ap_idx_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
        var v_tp_val_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
        var v_tp_idx_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
        var v_cpart_v_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
        var v_cpart_i_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
        var v_cids_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
        var v_cwts_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
        for (0..w) |r| {
            const rr = &self.ranks[r];
            v_final_h_vas[r] = rr.verify_final_h.va;
            v_logits_vas[r] = rr.verify_logits.va;
            v_preds_vas[r] = if (r == 0) rr.verify_preds_host.va else rr.verify_preds.va;
            v_ap_val_vas[r] = rr.verify_argmax_val.va;
            v_ap_idx_vas[r] = rr.verify_argmax_idx.va;
            v_tp_val_vas[r] = rr.verify_tp_val.va;
            v_tp_idx_vas[r] = rr.verify_tp_idx.va;
            v_cpart_v_vas[r] = rr.carry_part_vals.va;
            v_cpart_i_vas[r] = rr.carry_part_ids.va;
            v_cids_vas[r] = if (r == 0) rr.carry_ids_host.va else rr.carry_ids.va;
            v_cwts_vas[r] = if (r == 0) rr.carry_wts_host.va else rr.carry_wts.va;
        }

        engine.batch_items[0] = .{
            .sl = sl,
            .tokens = ver_in[0..block_w],
            .pos_start = @intCast(pos_before),
            .do_sample = false,
            .sampling = sl.sampling,
        };
        try forward.forwardBatchVerify(engine, engine.batch_items[0..1], .{
            .need_full_logits = is_stoch,
            .final_h_vas = v_final_h_vas,
            .logits_vas = v_logits_vas,
            .preds_vas = v_preds_vas,
            .argmax_part_val_vas = v_ap_val_vas,
            .argmax_part_idx_vas = v_ap_idx_vas,
            .tp_val_vas = v_tp_val_vas,
            .tp_idx_vas = v_tp_idx_vas,
            .base_bank = base_bank,
            .num_banks = if (use_banked_verify) @intCast(NUM_VERIFY_BANKS) else 0,
            .snap_pool_vas = snap_pool_vas,
            .solospec_mask_token_id = self.mask_token_id,
            .solospec_carry_topk = @intCast(topk),
            .solospec_carry_part_vals_vas = if (!is_stoch) v_cpart_v_vas else @splat(0),
            .solospec_carry_part_ids_vas = if (!is_stoch) v_cpart_i_vas else @splat(0),
            .solospec_carry_ids_vas = if (!is_stoch and (w == 1 or use_gpu_tp_carry_verify)) v_cids_vas else @splat(0),
            .solospec_carry_wts_vas = if (!is_stoch and (w == 1 or use_gpu_tp_carry_verify)) v_cwts_vas else @splat(0),
        });

        var ver_preds: [MAX_SOLOSPEC_BLOCK]u32 = @splat(0);
        var ver_carry_ids: [MAX_SOLOSPEC_BLOCK * CARRY_TOPK]u32 = @splat(self.mask_token_id);
        var ver_carry_wts: [MAX_SOLOSPEC_BLOCK * CARRY_TOPK]f32 = @splat(0.0);
        var n_accepted: usize = 0;
        var bonus_or_fix_tok: u32 = 0;

        if (!is_stoch) {
            if (comptime @import("builtin").cpu.arch == .x86_64) asm volatile ("lfence" ::: .{ .memory = true }) else if (comptime @import("builtin").cpu.arch == .aarch64) asm volatile ("dmb ishld" ::: .{ .memory = true });
            const verify_tp_mode = try resolveTpCarryMode(
                w,
                use_gpu_tp_carry_verify,
                if (engine.tp_group) |*tpg| tpg else null,
            );
            const p_ptr: [*]const u32 = @ptrCast(@alignCast(self.ranks[0].verify_preds_host.host_ptr.?));
            @memcpy(ver_preds[0..block_w], p_ptr[0..block_w]);
            switch (verify_tp_mode) {
                .use_gpu_outputs => {
                    const cid_ptr: [*]const u32 = @ptrCast(@alignCast(self.ranks[0].carry_ids_host.host_ptr.?));
                    const cwt_ptr: [*]const f32 = @ptrCast(@alignCast(self.ranks[0].carry_wts_host.host_ptr.?));
                    @memcpy(ver_carry_ids[0 .. block_w * CARRY_TOPK], cid_ptr[0 .. block_w * CARRY_TOPK]);
                    @memcpy(ver_carry_wts[0 .. block_w * CARRY_TOPK], cwt_ptr[0 .. block_w * CARRY_TOPK]);
                },
                .host_merge => {
                    try self.mergeTpPartArgmax(engine, block_w, topk, null, &ver_carry_ids, &ver_carry_wts);
                },
            }
            var acc: usize = 0;
            while (acc < k_draft) : (acc += 1) {
                if (ver_preds[acc] != draft_toks[acc]) break;
            }
            n_accepted = acc;
            bonus_or_fix_tok = ver_preds[n_accepted];
        } else {
            const d_logits = self.draft_logits_host[0 .. block_w * vocab_size];
            const t_logits = self.target_logits_host[0 .. block_w * vocab_size];
            try self.copyRankLogitsToHost(engine, t_logits, block_w, false);

            // Draft rows 1..block_w-1 propose tokens 0..k_draft-1; align with target rows 0..k_draft-1.
            // Copy target row 0..k_draft into [k_draft + 1] slice expected by verifyStochasticF32WithScratch.
            const vres = try verifyStochasticRows(
                engine.allocator,
                &self.verify_scratch,
                draft_toks[0..k_draft],
                d_logits[vocab_size .. block_w * vocab_size],
                t_logits[0 .. block_w * vocab_size],
                vocab_size,
                mc.final_logit_softcapping,
                @floatCast(sl.sampling.temperature),
                sl.sampling.top_k,
                @floatCast(sl.sampling.top_p),
                self.mask_token_id,
                req_rng,
            );
            n_accepted = vres.n_accepted;
            bonus_or_fix_tok = vres.bonus_or_fix_tok;
            extractCarryFromLogitsHost(
                t_logits[0 .. block_w * vocab_size],
                block_w,
                vocab_size,
                mc.final_logit_softcapping,
                self.mask_token_id,
                topk,
                &ver_carry_ids,
                &ver_carry_wts,
            );
        }

        const commit_n = n_accepted + 1;
        engine.total_spec_steps += 1;
        engine.total_spec_proposed += k_draft;
        engine.total_spec_accepted += n_accepted;

        // Shift unverified rows [commit_n .. block_w - 2] into prediction carry for the next block.
        const next_carry_len = if (block_w > commit_n + 1) (block_w - commit_n - 1) else 0;
        ss.has_carry = (next_carry_len > 0);
        ss.carry_len = next_carry_len;
        if (next_carry_len > 0) {
            const src_row_start = commit_n * CARRY_TOPK;
            const elem_cnt = next_carry_len * CARRY_TOPK;
            @memcpy(ss.carry_ids[0..elem_cnt], ver_carry_ids[src_row_start .. src_row_start + elem_cnt]);
            @memcpy(ss.carry_wts[0..elem_cnt], ver_carry_wts[src_row_start .. src_row_start + elem_cnt]);
        }

        if (use_banked_verify) {
            if (commit_n < block_w) {
                engine.truncateSequenceAllRanks(sl.slot_idx, pos_before + commit_n);
            }
            self.active_bank = @intCast((@as(u16, base_bank) + @as(u16, @intCast(n_accepted))) % NUM_VERIFY_BANKS);
        } else if (commit_n < block_w) {
            // Bank 0 (`draft_snap_pool`) is always populated; banks 1..num_banks-1 are enabled
            // once per-layer stride-snapshot hooks populate them (bounded 0..3 tok replay at S<=32).
            const valid_snap_mask: u64 = 1;
            const snap_bank = snap_sched.bestValidBankForCommit(commit_n, valid_snap_mask);
            const snap_off = snap_sched.bankPosOffset(snap_bank);
            const replay_cnt = commit_n - snap_off;
            sl.history.items.len = orig_hist_len + n_accepted;
            for (0..w) |r| {
                const rk = engine.rankAt(r);
                const rr = &self.ranks[r];
                if (snap_bank == 0) {
                    try rr.submitPoolStateCopy(engine.device, rk.q, rk.k.batch_copy_u32, &rk.slots[sl.slot_idx], rr.draft_snap_pool.va, false, q_pipe);
                } else {
                    try rr.submitBankStateCopy(engine.device, rk.q, rk.k.batch_copy_u32, &rk.slots[sl.slot_idx], @intCast(snap_bank), false, q_pipe);
                }
                try engine.device.submitBarrier(rk.q, &.{}, rk.sig);
            }
            for (0..w) |r| {
                const rk = engine.rankAt(r);
                try engine.device.waitSignal(rk.q, rk.sig, 10_000_000_000);
            }
            engine.truncateSequenceAllRanks(sl.slot_idx, pos_before + snap_off);

            if (replay_cnt > 0) {
                engine.batch_items[0] = .{
                    .sl = sl,
                    .tokens = ver_in[snap_off .. snap_off + replay_cnt],
                    .pos_start = @intCast(pos_before + snap_off),
                    .do_sample = false,
                    .sampling = sl.sampling,
                };
                var dummy_out: [1]u32 = .{0};
                try engine.forwardBatch(engine.batch_items[0..1], &dummy_out);
            }
        }

        sl.processed_pos = pos_before + commit_n;
        sl.history.items.len = orig_hist_len;
        engine.total_decode_steps += commit_n;

        var emit_toks: [MAX_SOLOSPEC_BLOCK]u32 = undefined;
        @memcpy(emit_toks[0..n_accepted], draft_toks[0..n_accepted]);
        emit_toks[n_accepted] = bonus_or_fix_tok;

        const saved_req_id = ss.last_req_id;
        for (emit_toks[0..commit_n]) |tok| {
            try engine.recordGeneratedToken(sl, tok);
            if (!sl.in_use or sl.req_id != saved_req_id) break;
        }
        if (sl.in_use and sl.req_id == saved_req_id) {
            if (engine.cfg.decode_snapshot_interval > 0 and
                (sl.processed_pos / engine.cfg.decode_snapshot_interval) > (pos_before / engine.cfg.decode_snapshot_interval))
            {
                try engine.captureRadixPrefix(sl);
            }
        } else {
            ss.reset();
        }
        return true;
    }

    fn mergeTpPartArgmax(
        self: *const SoloSpecRuntime,
        engine: anytype,
        m_tokens: usize,
        topk: usize,
        out_argmax: ?*[MAX_SOLOSPEC_BLOCK]u32,
        out_carry_ids: ?*[MAX_SOLOSPEC_BLOCK * CARRY_TOPK]u32,
        out_carry_wts: ?*[MAX_SOLOSPEC_BLOCK * CARRY_TOPK]f32,
    ) !void {
        const w: usize = @intCast(engine.tp_world);
        const per_rank = m_tokens * CARRY_PARTS * topk;
        const all_vals = try self.allocator.alloc(f32, w * per_rank);
        defer self.allocator.free(all_vals);
        const all_ids = try self.allocator.alloc(u32, w * per_rank);
        defer self.allocator.free(all_ids);
        var v_offs: [abi.HIX2_TP_MAX_WORLD]u32 = @splat(0);

        for (0..w) |r| {
            const rk = engine.rankAt(r);
            const rr = &self.ranks[r];
            v_offs[r] = rk.w.sh.vocab_start;
            try rr.arena.copyOut(engine.device, std.mem.sliceAsBytes(all_vals[r * per_rank ..][0..per_rank]), .{
                .va = rr.carry_part_vals.va,
                .offset = rr.carry_part_vals.offset,
                .size = per_rank * 4,
            });
            try rr.arena.copyOut(engine.device, std.mem.sliceAsBytes(all_ids[r * per_rank ..][0..per_rank]), .{
                .va = rr.carry_part_ids.va,
                .offset = rr.carry_part_ids.offset,
                .size = per_rank * 4,
            });
        }
        mergePartCandidatesHost(
            w,
            m_tokens,
            topk,
            v_offs[0..w],
            all_vals,
            all_ids,
            out_argmax,
            out_carry_ids,
            out_carry_wts,
        );
    }
};

pub const TpCarryMode = enum { use_gpu_outputs, host_merge };

pub fn resolveTpCarryMode(w: usize, use_gpu_tp_carry: bool, tpg_opt: anytype) !TpCarryMode {
    if (w <= 1) return .use_gpu_outputs;
    if (tpg_opt) |tpg| try tpg.checkAbort();
    return if (use_gpu_tp_carry) .use_gpu_outputs else .host_merge;
}

pub const prepareDraftInputs = adapter_mod.prepareDraftInputs;
pub const mergePartCandidatesHost = adapter_mod.mergePartCandidatesHost;
pub const extractCarryFromLogitsHost = adapter_mod.extractCarryFromLogitsHost;

fn sampleDraftRowExcludingMask(
    allocator: std.mem.Allocator,
    vs: *spec.VerifyScratch,
    row_logits: []const f32,
    softcap: f32,
    temp: f64,
    top_k: u32,
    top_p: f64,
    mask_token_id: u32,
    rng: *u64,
) !u32 {
    const vocab_size = row_logits.len;
    try vs.ensure(allocator, vocab_size);
    spec.prepareProbRowFromLogits(
        row_logits,
        vs.t_row[0..vocab_size],
        vs.q[0..vocab_size],
        vs.tmp_idx[0..vocab_size],
        softcap,
        temp,
        top_k,
        top_p,
        mask_token_id,
    );
    return spec.sampleCategorical(vs.q[0..vocab_size], rng);
}

fn verifyStochasticRows(
    allocator: std.mem.Allocator,
    vs: *spec.VerifyScratch,
    draft_tokens: []const u32,
    draft_logits_k_rows: []const f32,
    target_logits_k1_rows: []const f32,
    vocab_size: usize,
    softcap: f32,
    temp: f64,
    top_k: u32,
    top_p: f64,
    mask_token_id: u32,
    rng: *u64,
) !spec.VerifyResult {
    const k = draft_tokens.len;
    return spec.verifyStochasticF32WithMaskAndScratch(
        allocator,
        vs,
        draft_tokens,
        draft_logits_k_rows,
        target_logits_k1_rows[0 .. (k + 1) * vocab_size],
        vocab_size,
        softcap,
        temp,
        top_k,
        top_p,
        mask_token_id,
        rng,
    );
}

test "SoloSpec stochastic draft sampling and verification suppress mask_token_id after softcap" {
    var vs = spec.VerifyScratch{};
    defer vs.deinit(std.testing.allocator);
    var rng: u64 = 0x1234_5678_9ABC_DEF0;
    const d_row = [_]f32{ 0.1, 2.0, 99.0, 0.2 }; // id 2 = mask_token_id must be suppressed
    for (0..8) |_| {
        const tok = try sampleDraftRowExcludingMask(std.testing.allocator, &vs, &d_row, 0.0, 1.0, 0, 1.0, 2, &rng);
        try std.testing.expect(tok != 2);
    }
    const target_rows = [_]f32{
        0.1, 5.0, -5.0, 0.2,
        0.1, 5.0, -5.0, 0.2,
    };
    const vres = try verifyStochasticRows(std.testing.allocator, &vs, &.{1}, &d_row, &target_rows, 4, 0.0, 1.0, 0, 1.0, 2, &rng);
    try std.testing.expect(vres.n_accepted <= 1);

    // With softcap == temp == 1.0 and equal logits [0, 0] where mask=0, draft assigns q(1)=1.0
    // and target assigns p(1)=0.5, so acceptance rate of draft=1 must be ~50%, not ~73%.
    const sc_draft = [_]f32{ 0.0, 0.0 };
    const sc_target = [_]f32{ 0.0, 0.0, 0.0, 0.0 };
    var accept_cnt: usize = 0;
    var test_rng: u64 = 0x9E37_79B9_7F4A_7C15;
    for (0..400) |_| {
        const vr = try verifyStochasticRows(std.testing.allocator, &vs, &.{1}, &sc_draft, &sc_target, 2, 1.0, 1.0, 0, 1.0, 0, &test_rng);
        accept_cnt += vr.n_accepted;
    }
    try std.testing.expect(accept_cnt > 160 and accept_cnt < 240);
}

test "SoloSpecSlotState request-local PRNG is deterministic per seed" {
    var s1 = SoloSpecSlotState{};
    var s2 = SoloSpecSlotState{};
    const r1 = s1.ensurePrng(42);
    const r2 = s2.ensurePrng(42);
    try std.testing.expectEqual(r1.*, r2.*);
    _ = util.sampling.nextPrngU01(r1, 0);
    // Re-calling ensurePrng mid-request preserves state across scheduling interruptions
    try std.testing.expectEqual(r1.*, s1.ensurePrng(42).*);
    s1.reset();
    try std.testing.expectEqual(r2.*, s1.ensurePrng(42).*);
}

test "resolveTpCarryMode propagates P2P timeout abort instead of consuming shard outputs" {
    const FakeTpGroup = struct {
        aborted: bool,
        calls: usize = 0,
        fn checkAbort(self: *@This()) !void {
            self.calls += 1;
            if (self.aborted) return error.P2pTimeoutAbort;
        }
    };

    var ok_tp = FakeTpGroup{ .aborted = false };
    var bad_tp = FakeTpGroup{ .aborted = true };

    // TP=1 bypasses TP group check and reads local rank 0 outputs directly.
    try std.testing.expectEqual(TpCarryMode.use_gpu_outputs, try resolveTpCarryMode(1, false, @as(?*FakeTpGroup, &bad_tp)));
    try std.testing.expectEqual(@as(usize, 0), bad_tp.calls);

    // TP>1 healthy GPU carry path consumes GPU outputs after checking abort.
    try std.testing.expectEqual(TpCarryMode.use_gpu_outputs, try resolveTpCarryMode(2, true, @as(?*FakeTpGroup, &ok_tp)));
    try std.testing.expectEqual(@as(usize, 1), ok_tp.calls);

    // TP>1 fallback without GPU carry uses host merge when healthy.
    try std.testing.expectEqual(TpCarryMode.host_merge, try resolveTpCarryMode(4, false, @as(?*FakeTpGroup, &ok_tp)));
    try std.testing.expectEqual(@as(usize, 2), ok_tp.calls);

    // TP>1 timeout abort propagates error for both GPU carry and host-merge paths.
    try std.testing.expectError(error.P2pTimeoutAbort, resolveTpCarryMode(2, true, @as(?*FakeTpGroup, &bad_tp)));
    try std.testing.expectError(error.P2pTimeoutAbort, resolveTpCarryMode(4, false, @as(?*FakeTpGroup, &bad_tp)));
    try std.testing.expectEqual(@as(usize, 2), bad_tp.calls);

    // TP>1 without TP group keeps host merge fallback.
    try std.testing.expectEqual(TpCarryMode.host_merge, try resolveTpCarryMode(2, false, @as(?*FakeTpGroup, null)));
}
