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
const litetree_mod = spec.litetree;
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
    if (@sizeOf(abi.Hix2SoloSpecSharedRouterArgs) != 64) @compileError("Hix2SoloSpecSharedRouterArgs size mismatch");
    if (@sizeOf(abi.Hix2SoloSpecLiteTreeCandPartArgs) != 56) @compileError("Hix2SoloSpecLiteTreeCandPartArgs size mismatch");
    if (@sizeOf(abi.Hix2SoloSpecLiteTreeCandFinalArgs) != 56) @compileError("Hix2SoloSpecLiteTreeCandFinalArgs size mismatch");
    if (@sizeOf(abi.Hix2SoloSpecLiteTreeProjArgs) != 136) @compileError("Hix2SoloSpecLiteTreeProjArgs size mismatch");
    if (@sizeOf(abi.Hix2SoloSpecLiteTreeScoreArgs) != 128) @compileError("Hix2SoloSpecLiteTreeScoreArgs size mismatch");
    if (@sizeOf(abi.Hix2Qwen4QsaAttnTreeArgs) != 128) @compileError("Hix2Qwen4QsaAttnTreeArgs size mismatch");
    if (adapter_mod.MAX_SOLOSPEC_MOE_TOPK != @import("../../loader/model_config.zig").MAX_MOE_TOPK_SUPPORTED) {
        @compileError("MAX_SOLOSPEC_MOE_TOPK must match model_config.MAX_MOE_TOPK_SUPPORTED");
    }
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
    row_weights_dev: arena_mod.VramSlice,

    lt_wu_va: u64 = 0,
    lt_wv_va: u64 = 0,
    lt_w_unary_va: u64 = 0,
    lt_wh_va: u64 = 0,
    lt_pos_emb_va: u64 = 0,
    lt_mlp0_w_va: u64 = 0,
    lt_mlp0_b_va: u64 = 0,
    lt_mlp2_w_va: u64 = 0,
    lt_mlp2_b_va: u64 = 0,
    lt_scale_lp_va: u64 = 0,
    lt_scale_bi_va: u64 = 0,
    lt_part_vals: arena_mod.VramSlice = .{ .va = 0, .offset = 0, .size = 0 },
    lt_part_ids: arena_mod.VramSlice = .{ .va = 0, .offset = 0, .size = 0 },
    lt_part_ml: arena_mod.VramSlice = .{ .va = 0, .offset = 0, .size = 0 },
    lt_cand_ids: arena_mod.VramSlice = .{ .va = 0, .offset = 0, .size = 0 },
    lt_cand_lp: arena_mod.VramSlice = .{ .va = 0, .offset = 0, .size = 0 },
    lt_u: arena_mod.VramSlice = .{ .va = 0, .offset = 0, .size = 0 },
    lt_v: arena_mod.VramSlice = .{ .va = 0, .offset = 0, .size = 0 },
    lt_unary: arena_mod.VramSlice = .{ .va = 0, .offset = 0, .size = 0 },
    lt_hfeat: arena_mod.VramSlice = .{ .va = 0, .offset = 0, .size = 0 },
    lt_scores: arena_mod.VramSlice = .{ .va = 0, .offset = 0, .size = 0 },
    lt_tree_mask: arena_mod.VramSlice = .{ .va = 0, .offset = 0, .size = 0 },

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
    kcomp_snap_off: usize = 0,
    kcomp_snap_slot_bytes: usize = 0,
    kcomp_compress_ratio: u32 = 0,
    kcomp_row_bytes: usize = 0,
    kcomp_saved_blk_start: usize = 0,
    kcomp_saved_bytes: usize = 0,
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
        lt_weights: ?*const litetree_mod.LiteTreeWeightsHost,
        block_cap_override: usize,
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
        const block_cap: usize = @max(@as(usize, 2), @min(block_cap_override, MAX_SOLOSPEC_BLOCK));
        const kcomp_row_bytes: usize = @as(usize, mc.indexer_head_dim) * 2;
        const max_kcomp_blks: usize = if (mc.indexer_compress_ratio > 0 and kcomp_row_bytes > 0)
            ((block_cap + @as(usize, mc.indexer_compress_ratio) - 1) / @as(usize, mc.indexer_compress_ratio)) + 1
        else
            0;
        const kcomp_snap_slot_bytes: usize = if (max_kcomp_blks > 0)
            std.mem.alignForward(usize, max_kcomp_blks * kcomp_row_bytes, 256)
        else
            0;
        const kcomp_total_bytes: usize = ref_slot.qsa_idx_k_comp.len * kcomp_snap_slot_bytes;
        if (kcomp_total_bytes > 0) {
            max_snap_descs += ref_slot.qsa_idx_k_comp.len;
        }
        const runtime_scratch = adapter_mod.computeSoloSpecRuntimeScratchBytesForBlock(
            block_cap,
            bundle.cfg.r,
            H,
            v_loc,
            fixed_snap_stride,
            1 + NUM_BANK_POOLS,
        );
        const lt_vram: usize = if (lt_weights) |ltw|
            adapter_mod.computeSoloSpecLiteTreeVramBytes(.{
                .d_embed = ltw.cfg.d_embed,
                .depth = ltw.cfg.depth,
                .topk = ltw.cfg.topk,
                .r = ltw.cfg.r,
                .d_h = ltw.cfg.d_h,
                .hid = ltw.cfg.hid,
                .m_h = ltw.cfg.m_h,
            }, block_cap)
        else
            0;
        const total_vram = lora_vram + runtime_scratch + lt_vram + kcomp_total_bytes + 4096;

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
        const row_weights_dev = try arena.alloc(MAX_SOLOSPEC_BLOCK * 4 + 64, 256);
        const eff_rw = bundle.cfg.effectiveRowWeights(MAX_SOLOSPEC_BLOCK);
        try arena.copyIn(device, row_weights_dev, std.mem.sliceAsBytes(&eff_rw));

        var lt_wu_va: u64 = 0;
        var lt_wv_va: u64 = 0;
        var lt_w_unary_va: u64 = 0;
        var lt_wh_va: u64 = 0;
        var lt_pos_emb_va: u64 = 0;
        var lt_mlp0_w_va: u64 = 0;
        var lt_mlp0_b_va: u64 = 0;
        var lt_mlp2_w_va: u64 = 0;
        var lt_mlp2_b_va: u64 = 0;
        var lt_scale_lp_va: u64 = 0;
        var lt_scale_bi_va: u64 = 0;
        var lt_part_vals: arena_mod.VramSlice = .{ .va = 0, .offset = 0, .size = 0 };
        var lt_part_ids: arena_mod.VramSlice = .{ .va = 0, .offset = 0, .size = 0 };
        var lt_part_ml: arena_mod.VramSlice = .{ .va = 0, .offset = 0, .size = 0 };
        var lt_cand_ids: arena_mod.VramSlice = .{ .va = 0, .offset = 0, .size = 0 };
        var lt_cand_lp: arena_mod.VramSlice = .{ .va = 0, .offset = 0, .size = 0 };
        var lt_u: arena_mod.VramSlice = .{ .va = 0, .offset = 0, .size = 0 };
        var lt_v: arena_mod.VramSlice = .{ .va = 0, .offset = 0, .size = 0 };
        var lt_unary: arena_mod.VramSlice = .{ .va = 0, .offset = 0, .size = 0 };
        var lt_hfeat: arena_mod.VramSlice = .{ .va = 0, .offset = 0, .size = 0 };
        var lt_scores: arena_mod.VramSlice = .{ .va = 0, .offset = 0, .size = 0 };
        var lt_tree_mask: arena_mod.VramSlice = .{ .va = 0, .offset = 0, .size = 0 };
        if (lt_weights) |ltw| {
            const up = struct {
                fn f32Slice(ar: *arena_mod.VramArena, dev: hal.DeviceHAL, vals: []const f32) !u64 {
                    const bytes = std.mem.sliceAsBytes(vals);
                    const s = try ar.alloc(@max(bytes.len, 64), 256);
                    try ar.copyIn(dev, s, bytes);
                    return s.va;
                }
            };
            lt_wu_va = try up.f32Slice(&arena, device, ltw.wu);
            lt_wv_va = try up.f32Slice(&arena, device, ltw.wv);
            lt_w_unary_va = try up.f32Slice(&arena, device, ltw.w_unary);
            lt_wh_va = try up.f32Slice(&arena, device, ltw.wh);
            lt_pos_emb_va = try up.f32Slice(&arena, device, ltw.pos_emb);
            lt_mlp0_w_va = try up.f32Slice(&arena, device, ltw.mlp0_w);
            lt_mlp0_b_va = try up.f32Slice(&arena, device, ltw.mlp0_b);
            lt_mlp2_w_va = try up.f32Slice(&arena, device, ltw.mlp2_w);
            lt_mlp2_b_va = try up.f32Slice(&arena, device, &.{ltw.mlp2_b});
            lt_scale_lp_va = try up.f32Slice(&arena, device, &.{ltw.scale_lp});
            lt_scale_bi_va = try up.f32Slice(&arena, device, &.{ltw.scale_bi});

            const lt_depth: usize = @max(@as(usize, 1), @min(block_cap -| 1, @as(usize, ltw.cfg.depth)));
            const lt_k: usize = @intCast(ltw.cfg.topk);
            const lt_r: usize = @intCast(ltw.cfg.r);
            const lt_mh: usize = @intCast(ltw.cfg.m_h);
            lt_part_vals = try arena.alloc(lt_depth * CARRY_PARTS * lt_k * 4 + 256, 256);
            lt_part_ids = try arena.alloc(lt_depth * CARRY_PARTS * lt_k * 4 + 256, 256);
            lt_part_ml = try arena.alloc(lt_depth * CARRY_PARTS * 8 + 256, 256);
            lt_cand_ids = try arena.alloc(lt_depth * lt_k * 4 + 256, 256);
            lt_cand_lp = try arena.alloc(lt_depth * lt_k * 4 + 256, 256);
            lt_u = try arena.alloc((lt_depth * lt_k + 1) * lt_r * 4 + 256, 256);
            lt_v = try arena.alloc(lt_depth * lt_k * lt_r * 4 + 256, 256);
            lt_unary = try arena.alloc(lt_depth * lt_k * 4 + 256, 256);
            lt_hfeat = try arena.alloc(lt_depth * lt_mh * 4 + 256, 256);
            lt_scores = try arena.alloc(lt_depth * (lt_k + 1) * lt_k * 4 + 256, 256);
            lt_tree_mask = try arena.alloc(MAX_SOLOSPEC_BLOCK * 8 + 64, 256);
        }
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
        const draft_snap_pool = try arena.alloc(@max(fixed_snap_stride + kcomp_total_bytes, 64), 256);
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
            .row_weights_dev = row_weights_dev,
            .lt_wu_va = lt_wu_va,
            .lt_wv_va = lt_wv_va,
            .lt_w_unary_va = lt_w_unary_va,
            .lt_wh_va = lt_wh_va,
            .lt_pos_emb_va = lt_pos_emb_va,
            .lt_mlp0_w_va = lt_mlp0_w_va,
            .lt_mlp0_b_va = lt_mlp0_b_va,
            .lt_mlp2_w_va = lt_mlp2_w_va,
            .lt_mlp2_b_va = lt_mlp2_b_va,
            .lt_scale_lp_va = lt_scale_lp_va,
            .lt_scale_bi_va = lt_scale_bi_va,
            .lt_part_vals = lt_part_vals,
            .lt_part_ids = lt_part_ids,
            .lt_part_ml = lt_part_ml,
            .lt_cand_ids = lt_cand_ids,
            .lt_cand_lp = lt_cand_lp,
            .lt_u = lt_u,
            .lt_v = lt_v,
            .lt_unary = lt_unary,
            .lt_hfeat = lt_hfeat,
            .lt_scores = lt_scores,
            .lt_tree_mask = lt_tree_mask,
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
            .kcomp_snap_off = fixed_snap_stride,
            .kcomp_snap_slot_bytes = kcomp_snap_slot_bytes,
            .kcomp_compress_ratio = mc.indexer_compress_ratio,
            .kcomp_row_bytes = kcomp_row_bytes,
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

    fn flushSnapCopyDescs(
        self: *SoloSpecRankRuntime,
        device: hal.DeviceHAL,
        q: hal.QueueHandle,
        batch_copy_u32: hal.KernelDesc,
        n_descs: usize,
        opts: hal.DispatchOpts,
    ) !void {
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

    pub fn submitPoolStateCopyEx(
        self: *SoloSpecRankRuntime,
        device: hal.DeviceHAL,
        q: hal.QueueHandle,
        batch_copy_u32: hal.KernelDesc,
        sl: *const types.Qwen4SeqSlot,
        pool_va: u64,
        is_save: bool,
        include_kcomp: bool,
        kcomp_pos_start: usize,
        kcomp_span_len: usize,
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
        if (include_kcomp and self.kcomp_snap_slot_bytes > 0 and sl.qsa_idx_k_comp.len > 0) {
            if (is_save) {
                var saved_blk: usize = 0;
                var saved_bytes: usize = 0;
                for (sl.qsa_idx_k_comp, 0..) |s, qi| {
                    if (computeKcompSnapRange(
                        kcomp_pos_start,
                        kcomp_span_len,
                        self.kcomp_compress_ratio,
                        self.kcomp_row_bytes,
                        s.size,
                        self.kcomp_snap_slot_bytes,
                    )) |kr| {
                        const snap_va = pool_va + self.kcomp_snap_off + qi * self.kcomp_snap_slot_bytes;
                        self.snap_descs_host[n_descs] = .{
                            .src_va = s.va + kr.tensor_off,
                            .dst_va = snap_va,
                            .count_u32 = @intCast(kr.copy_bytes / 4),
                            .pad = 0,
                        };
                        n_descs += 1;
                        saved_blk = kr.blk_start;
                        saved_bytes = kr.copy_bytes;
                    }
                }
                self.kcomp_saved_blk_start = saved_blk;
                self.kcomp_saved_bytes = saved_bytes;
            } else if (self.kcomp_saved_bytes > 0) {
                for (sl.qsa_idx_k_comp, 0..) |s, qi| {
                    const tensor_off = self.kcomp_saved_blk_start * self.kcomp_row_bytes;
                    if (s.size <= tensor_off) continue;
                    const copy_bytes = @min(self.kcomp_saved_bytes, s.size - tensor_off);
                    if (copy_bytes == 0 or (copy_bytes % 4) != 0) continue;
                    const snap_va = pool_va + self.kcomp_snap_off + qi * self.kcomp_snap_slot_bytes;
                    self.snap_descs_host[n_descs] = .{
                        .src_va = snap_va,
                        .dst_va = s.va + tensor_off,
                        .count_u32 = @intCast(copy_bytes / 4),
                        .pad = 0,
                    };
                    n_descs += 1;
                }
            }
        }
        try self.flushSnapCopyDescs(device, q, batch_copy_u32, n_descs, opts);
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
        try self.submitPoolStateCopyEx(device, q, batch_copy_u32, sl, pool_va, is_save, false, 0, 0, opts);
    }

    pub fn submitKcompRestoreDirty(
        self: *SoloSpecRankRuntime,
        device: hal.DeviceHAL,
        q: hal.QueueHandle,
        batch_copy_u32: hal.KernelDesc,
        sl: *const types.Qwen4SeqSlot,
        dirty_pos_start: usize,
        dirty_end_excl: usize,
        opts: hal.DispatchOpts,
    ) !void {
        if (self.kcomp_snap_slot_bytes == 0 or self.kcomp_saved_bytes == 0 or sl.qsa_idx_k_comp.len == 0) return;
        var n_descs: usize = 0;
        for (sl.qsa_idx_k_comp, 0..) |s, qi| {
            if (computeKcompRestoreSlice(
                self.kcomp_saved_blk_start,
                self.kcomp_saved_bytes,
                dirty_pos_start,
                dirty_end_excl,
                self.kcomp_compress_ratio,
                self.kcomp_row_bytes,
                s.size,
            )) |rs| {
                const snap_va = self.draft_snap_pool.va + self.kcomp_snap_off + qi * self.kcomp_snap_slot_bytes;
                self.snap_descs_host[n_descs] = .{
                    .src_va = snap_va + rs.snap_rel_off,
                    .dst_va = s.va + rs.tensor_off,
                    .count_u32 = @intCast(rs.copy_bytes / 4),
                    .pad = 0,
                };
                n_descs += 1;
            }
        }
        try self.flushSnapCopyDescs(device, q, batch_copy_u32, n_descs, opts);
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
    litetree_mode: litetree_mod.LiteTreeMode = .auto,
    block_mode: litetree_mod.SoloSpecBlockMode = .auto,
    litetree_active: bool = false,
    litetree_cfg: litetree_mod.LiteTreeConfig = .{},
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
        litetree_mode: litetree_mod.LiteTreeMode,
        block_mode: litetree_mod.SoloSpecBlockMode,
    ) !SoloSpecRuntime {
        var bundle = try adapter_mod.loadAdapterDir(allocator, io, adapter_dir);
        defer bundle.deinit();

        const mc = &engine.w.mc;
        if (bundle.cfg.moe_top_k) |ak| {
            if (ak == 0 or ak > mc.n_routed_experts or ak > adapter_mod.MAX_SOLOSPEC_MOE_TOPK) {
                return error.InvalidSoloSpecMoeTopK;
            }
        }
        const adapter_block_size = bundle.cfg.block_size;
        const banked_eligible = isBankedVerifyEligibleForConfig(
            engine.w.expert_pager != null,
            engine.qsa_ws != null,
            engine.w.num_ple_layers,
            mc.ple_conv_kernel_size,
            mc.ngram_size,
            mc.indexer_compress_ratio,
        );
        bundle.cfg.block_size = litetree_mod.resolveEffectiveBlockSize(
            block_mode,
            adapter_block_size,
            banked_eligible,
            NUM_VERIFY_BANKS,
            MAX_SOLOSPEC_BLOCK,
        );

        const mask_tok_id: u32 = bundle.cfg.mask_token_id orelse cli_mask_token_id orelse blk: {
            // Default Qwen3.5/3.6/3.8 <|fim_pad|> ID when config/tokenizer omitted.
            if (mc.vocab_size > 248077) break :blk 248077;
            return error.MissingSoloSpecMaskTokenId;
        };
        if (mask_tok_id >= mc.vocab_size) return error.InvalidSoloSpecMaskTokenId;
        bundle.cfg.mask_token_id = mask_tok_id;

        var lt_weights_opt: ?litetree_mod.LiteTreeWeightsHost = null;
        defer if (lt_weights_opt) |*lw| lw.deinit();
        const want_lt = (litetree_mode == .on) or (litetree_mode == .auto and (bundle.cfg.litetree_enabled or bundle.cfg.has_litetree));
        if (want_lt) {
            lt_weights_opt = try litetree_mod.loadLiteTreeWeightsFromAdapterDir(
                allocator,
                io,
                adapter_dir,
                bundle.cfg.litetreeDepth15Path(),
                bundle.cfg.litetreeDepth31Path(),
                @intCast(bundle.cfg.block_size),
            );
            if (lt_weights_opt) |*lw| {
                if (lw.cfg.d_embed != mc.hidden_size or lw.cfg.d_h != mc.hidden_size) {
                    if (litetree_mode == .on) return error.LiteTreeDimMismatch;
                    lw.deinit();
                    lt_weights_opt = null;
                }
            } else if (litetree_mode == .on) {
                return error.MissingLiteTreeWeights;
            }
        }

        const w: usize = @intCast(engine.tp_world);
        const ranks = try allocator.alloc(SoloSpecRankRuntime, w);
        errdefer allocator.free(ranks);
        var inited: usize = 0;
        errdefer for (ranks[0..inited]) |*rr| rr.deinit(allocator, engine.device);

        const lt_ptr: ?*const litetree_mod.LiteTreeWeightsHost = if (lt_weights_opt) |*lw| lw else null;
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
                lt_ptr,
                @intCast(bundle.cfg.block_size),
            );
            inited = r + 1;
        }

        const n_slots = @max(@as(usize, 1), engine.slots.len);
        const slots = try allocator.alloc(SoloSpecSlotState, n_slots);
        errdefer allocator.free(slots);
        for (slots) |*sl| sl.* = .{};

        const lt_active = (lt_weights_opt != null);
        const eff_banked_for_block = banked_eligible and (bundle.cfg.block_size <= NUM_VERIFY_BANKS);
        std.debug.print(
            "[solospec] block_w={d} (mode={s}, adapter={d}, banked_verify={s}), litetree={s} (mode={s}), moe_routing={s}, ple_draft={s}, qsa_draft={s}\n",
            .{
                bundle.cfg.block_size,
                litetree_mod.soloSpecBlockModeName(block_mode),
                adapter_block_size,
                if (eff_banked_for_block) "on" else "off",
                if (lt_active) "on" else "off",
                litetree_mod.liteTreeModeName(litetree_mode),
                @tagName(bundle.cfg.moe_routing),
                @tagName(bundle.cfg.ple_draft_input_mode),
                @tagName(bundle.cfg.qsa_draft_attention),
            },
        );

        return .{
            .allocator = allocator,
            .cfg = bundle.cfg,
            .mask_token_id = mask_tok_id,
            .litetree_mode = litetree_mode,
            .block_mode = block_mode,
            .litetree_active = lt_active,
            .litetree_cfg = if (lt_weights_opt) |lw| lw.cfg else .{},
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
            try rr.submitPoolStateCopyEx(engine.device, rk.q, rk.k.batch_copy_u32, &rk.slots[sl.slot_idx], rr.draft_snap_pool.va, true, true, pos_before, block_w, q_pipe);
        }

        // Temporarily populate PLE draft tokens (top1 carry or mask) matching adapter training.
        const orig_hist_len = sl.history.items.len;
        var dummy_draft_pad: [MAX_SOLOSPEC_BLOCK]u32 = undefined;
        adapter_mod.fillPleDraftPad(
            self.cfg.ple_draft_input_mode,
            self.mask_token_id,
            k_draft,
            ss.has_carry,
            ss.carry_len,
            &ss.carry_ids,
            dummy_draft_pad[0..k_draft],
        );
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
                .solospec_bidir = adapter_mod.isQsaBidirDraftActive(true, self.cfg.qsa_draft_attention),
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

        // Restore live slot state cleanly to pre-draft `pos_before` (including touched k_comp blocks) before Pass 2 Verify.
        for (0..w) |r| {
            const rk = engine.rankAt(r);
            const rr = &self.ranks[r];
            try rr.submitPoolStateCopyEx(engine.device, rk.q, rk.k.batch_copy_u32, &rk.slots[sl.slot_idx], rr.draft_snap_pool.va, false, true, pos_before, block_w, q_pipe);
        }

        // Optional LiteTree GPU head re-scoring & greedy tree construction (when active & room >= 3).
        if (self.litetree_active and k_draft >= 2 and
            self.litetree_cfg.r <= 512 and self.litetree_cfg.m_h <= 64 and
            self.litetree_cfg.topk <= abi.HIX2_SOLOSPEC_MAX_LITETREE_K)
        {
            if (try self.buildLiteTreePlanGpu(engine, anchor_tok, block_w)) |plan| {
                if (!plan.isDegenerateChain()) {
                    return try self.runLiteTreeBranchVerify(
                        engine,
                        sl,
                        ss,
                        &plan,
                        pos_before,
                        orig_hist_len,
                        block_w,
                        topk,
                        is_stoch,
                        req_rng,
                        snap_sched,
                    );
                }
                // Degenerate chain tree: only replace proposals on greedy decode.
                // On stochastic decode, verifyStochasticRows reads the original sampled draft
                // distribution, so replacing sampled tokens with deterministic tree tokens biases output.
                if (!is_stoch) {
                    applyDegenerateChainTokens(draft_toks[0..k_draft], &plan);
                }
            }
        }

        // Update proposal & history for Pass 2 Verify.
        @memcpy(ver_in[1..block_w], draft_toks[0..k_draft]);
        @memcpy(sl.history.items[orig_hist_len .. orig_hist_len + k_draft], draft_toks[0..k_draft]);

        // --- PASS 2: Verify (LoRA OFF + Causal attention) ---
        const use_banked_verify: bool = (block_w <= NUM_VERIFY_BANKS and
            isBankedVerifyEligibleForConfig(
                engine.w.expert_pager != null,
                engine.qsa_ws != null,
                engine.w.num_ple_layers,
                mc.ple_conv_kernel_size,
                mc.ngram_size,
                mc.indexer_compress_ratio,
            ) and
            sl.mrope_pos.len == 0 and
            sl.vis_emb.len == 0 and
            sl.rope_delta == 0);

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
                for (0..w) |r| {
                    const rk = engine.rankAt(r);
                    try self.ranks[r].submitKcompRestoreDirty(engine.device, rk.q, rk.k.batch_copy_u32, &rk.slots[sl.slot_idx], pos_before + commit_n, pos_before + block_w, q_pipe);
                    try engine.device.submitBarrier(rk.q, &.{}, rk.sig);
                }
                for (0..w) |r| {
                    const rk = engine.rankAt(r);
                    try engine.device.waitSignal(rk.q, rk.sig, 10_000_000_000);
                }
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
                    try rr.submitPoolStateCopyEx(engine.device, rk.q, rk.k.batch_copy_u32, &rk.slots[sl.slot_idx], rr.draft_snap_pool.va, false, true, pos_before, block_w, q_pipe);
                } else {
                    try rr.submitBankStateCopy(engine.device, rk.q, rk.k.batch_copy_u32, &rk.slots[sl.slot_idx], @intCast(snap_bank), false, q_pipe);
                    try rr.submitKcompRestoreDirty(engine.device, rk.q, rk.k.batch_copy_u32, &rk.slots[sl.slot_idx], pos_before + snap_off, pos_before + block_w, q_pipe);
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

    fn buildLiteTreePlanGpu(
        self: *SoloSpecRuntime,
        engine: anytype,
        root_id: u32,
        block_w: usize,
    ) !?litetree_mod.TreePlan {
        const w: usize = @intCast(engine.tp_world);
        const mc = &engine.w.mc;
        const depth: u32 = @intCast(@min(block_w -| 1, @as(usize, self.litetree_cfg.depth)));
        const k_cand: u32 = self.litetree_cfg.topk;
        if (depth == 0 or k_cand == 0 or k_cand > abi.HIX2_SOLOSPEC_MAX_LITETREE_K) return null;
        const n_parts: u32 = abi.HIX2_SOLOSPEC_CARRY_PARTS;

        for (0..w) |r| {
            const rk = engine.rankAt(r);
            const rr = &self.ranks[r];
            const v_loc: u32 = rk.w.sh.vocab_local;
            const local_mask_tok: u32 = if (self.mask_token_id >= rk.w.sh.vocab_start and
                self.mask_token_id < rk.w.sh.vocab_start + v_loc)
                self.mask_token_id - rk.w.sh.vocab_start
            else
                std.math.maxInt(u32);
            const cp_args = abi.Hix2SoloSpecLiteTreeCandPartArgs{
                .logits_va = rr.draft_logits.va,
                .part_vals_va = rr.lt_part_vals.va,
                .part_ids_va = rr.lt_part_ids.va,
                .part_ml_va = rr.lt_part_ml.va,
                .m_draft = depth,
                .vocab_size = v_loc,
                .num_parts = n_parts,
                .k_cand = k_cand,
                .mask_token_id = local_mask_tok,
                .softcap = mc.final_logit_softcapping,
            };
            try engine.device.submitKernelEx(rk.q, rk.k.solospec.litetree_cand_part, .{ n_parts, depth, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&cp_args), null, q_pipe);
        }

        const dk: usize = @as(usize, depth) * @as(usize, k_cand);
        const cand_ids_host = try self.allocator.alloc(u32, dk);
        defer self.allocator.free(cand_ids_host);
        const cand_lp_host = try self.allocator.alloc(f32, dk);
        defer self.allocator.free(cand_lp_host);

        const rk0 = engine.rankAt(0);
        const rr0 = &self.ranks[0];
        if (w == 1) {
            const cf_args = abi.Hix2SoloSpecLiteTreeCandFinalArgs{
                .part_vals_va = rr0.lt_part_vals.va,
                .part_ids_va = rr0.lt_part_ids.va,
                .part_ml_va = rr0.lt_part_ml.va,
                .out_ids_va = rr0.lt_cand_ids.va,
                .out_lp_va = rr0.lt_cand_lp.va,
                .m_draft = depth,
                .num_parts = n_parts,
                .k_cand = k_cand,
                .pad = 0,
            };
            try engine.device.submitKernelEx(rk0.q, rk0.k.solospec.litetree_cand_final, .{ depth, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&cf_args), null, q_pipe);
        } else {
            // Wait for litetree_cand_part on all TP ranks before reading partial results to host.
            for (0..w) |r| {
                const rk = engine.rankAt(r);
                try engine.device.submitBarrier(rk.q, &.{}, rk.sig);
            }
            for (0..w) |r| {
                const rk = engine.rankAt(r);
                try engine.device.waitSignal(rk.q, rk.sig, 10_000_000_000);
            }
            // TP>1: merge per-rank part top-K & online log_sum_exp cleanly on host (few hundred KB) and upload to rank 0.
            const per_rank = dk * n_parts;
            const ml_per_rank = @as(usize, depth) * n_parts * 2;
            const all_vals = try self.allocator.alloc(f32, w * per_rank);
            defer self.allocator.free(all_vals);
            const all_ids = try self.allocator.alloc(u32, w * per_rank);
            defer self.allocator.free(all_ids);
            const all_ml = try self.allocator.alloc(f32, w * ml_per_rank);
            defer self.allocator.free(all_ml);
            for (0..w) |r| {
                const rr = &self.ranks[r];
                try rr.arena.copyOut(engine.device, std.mem.sliceAsBytes(all_vals[r * per_rank ..][0..per_rank]), .{
                    .va = rr.lt_part_vals.va,
                    .offset = rr.lt_part_vals.offset,
                    .size = per_rank * 4,
                });
                try rr.arena.copyOut(engine.device, std.mem.sliceAsBytes(all_ids[r * per_rank ..][0..per_rank]), .{
                    .va = rr.lt_part_ids.va,
                    .offset = rr.lt_part_ids.offset,
                    .size = per_rank * 4,
                });
                try rr.arena.copyOut(engine.device, std.mem.sliceAsBytes(all_ml[r * ml_per_rank ..][0..ml_per_rank]), .{
                    .va = rr.lt_part_ml.va,
                    .offset = rr.lt_part_ml.offset,
                    .size = ml_per_rank * 4,
                });
            }
            const rc_n: usize = @as(usize, n_parts) * @as(usize, k_cand);
            for (0..@as(usize, depth)) |d| {
                var gmax: f32 = -1.0e30;
                for (0..w) |r| {
                    for (0..n_parts) |p| {
                        const ml = all_ml[r * ml_per_rank + (d * n_parts + p) * 2 ..][0..2];
                        if (ml[1] > 0.0 and ml[0] > gmax) gmax = ml[0];
                    }
                }
                var gsum: f64 = 0.0;
                for (0..w) |r| {
                    for (0..n_parts) |p| {
                        const ml = all_ml[r * ml_per_rank + (d * n_parts + p) * 2 ..][0..2];
                        if (ml[1] > 0.0) gsum += @as(f64, ml[1]) * @exp(@as(f64, ml[0] - gmax));
                    }
                }
                const lse: f32 = gmax + @as(f32, @floatCast(@log(@max(gsum, 1e-30))));
                var best_v: [abi.HIX2_SOLOSPEC_MAX_LITETREE_K]f32 = @splat(-1.0e30);
                var best_id: [abi.HIX2_SOLOSPEC_MAX_LITETREE_K]u32 = @splat(std.math.maxInt(u32));
                for (0..w) |r| {
                    const v_off = engine.rankAt(r).w.sh.vocab_start;
                    const base = r * per_rank + d * rc_n;
                    for (0..rc_n) |ci| {
                        const rid = all_ids[base + ci];
                        if (rid == std.math.maxInt(u32)) continue;
                        const gid = rid + v_off;
                        const val = all_vals[base + ci];
                        var dup = false;
                        for (0..@as(usize, k_cand)) |k| {
                            if (best_id[k] == gid) {
                                dup = true;
                                break;
                            }
                        }
                        if (dup) continue;
                        var ins: ?usize = null;
                        for (0..@as(usize, k_cand)) |k| {
                            if (val > best_v[k] or (val == best_v[k] and gid < best_id[k])) {
                                ins = k;
                                break;
                            }
                        }
                        if (ins) |pos| {
                            var j: usize = k_cand - 1;
                            while (j > pos) : (j -= 1) {
                                best_v[j] = best_v[j - 1];
                                best_id[j] = best_id[j - 1];
                            }
                            best_v[pos] = val;
                            best_id[pos] = gid;
                        }
                    }
                }
                for (0..@as(usize, k_cand)) |k| {
                    cand_ids_host[d * k_cand + k] = best_id[k];
                    cand_lp_host[d * k_cand + k] = best_v[k] - lse;
                }
            }
            try rr0.arena.copyIn(engine.device, rr0.lt_cand_ids, std.mem.sliceAsBytes(cand_ids_host));
            try rr0.arena.copyIn(engine.device, rr0.lt_cand_lp, std.mem.sliceAsBytes(cand_lp_host));
        }

        const proj_args = abi.Hix2SoloSpecLiteTreeProjArgs{
            .embed_data_va = rk0.w.embed_row_i8.va,
            .embed_scale_va = rk0.w.embed_row_scale.va,
            .hidden_va = rr0.verify_final_h.va,
            .cand_ids_va = rr0.lt_cand_ids.va,
            .wu_va = rr0.lt_wu_va,
            .wv_va = rr0.lt_wv_va,
            .w_unary_va = rr0.lt_w_unary_va,
            .wh_va = rr0.lt_wh_va,
            .out_u_va = rr0.lt_u.va,
            .out_v_va = rr0.lt_v.va,
            .out_unary_va = rr0.lt_unary.va,
            .out_hfeat_va = rr0.lt_hfeat.va,
            .root_id = root_id,
            .depth = depth,
            .k_cand = k_cand,
            .d_embed = self.litetree_cfg.d_embed,
            .d_h = self.litetree_cfg.d_h,
            .r_dim = self.litetree_cfg.r,
            .m_h = self.litetree_cfg.m_h,
            .embed_is_f16 = 0,
            .vocab_size = mc.vocab_size,
            .pad = 0,
        };
        try engine.device.submitKernelEx(rk0.q, rk0.k.solospec.litetree_proj, .{ depth * k_cand + 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&proj_args), null, q_pipe);

        const score_args = abi.Hix2SoloSpecLiteTreeScoreArgs{
            .u_va = rr0.lt_u.va,
            .v_va = rr0.lt_v.va,
            .unary_va = rr0.lt_unary.va,
            .hfeat_va = rr0.lt_hfeat.va,
            .pos_emb_va = rr0.lt_pos_emb_va,
            .cand_lp_va = rr0.lt_cand_lp.va,
            .mlp0_w_va = rr0.lt_mlp0_w_va,
            .mlp0_b_va = rr0.lt_mlp0_b_va,
            .mlp2_w_va = rr0.lt_mlp2_w_va,
            .mlp2_b_va = rr0.lt_mlp2_b_va,
            .scale_lp_va = rr0.lt_scale_lp_va,
            .scale_bi_va = rr0.lt_scale_bi_va,
            .out_scores_va = rr0.lt_scores.va,
            .depth = depth,
            .k_cand = k_cand,
            .r_dim = self.litetree_cfg.r,
            .m_h = self.litetree_cfg.m_h,
            .hid_dim = self.litetree_cfg.hid,
            .pad = 0,
        };
        try engine.device.submitKernelEx(rk0.q, rk0.k.solospec.litetree_score, .{ depth, k_cand + 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&score_args), null, q_pipe);
        try engine.device.submitBarrier(rk0.q, &.{}, rk0.sig);
        try engine.device.waitSignal(rk0.q, rk0.sig, 10_000_000_000);

        if (w == 1) {
            try rr0.arena.copyOut(engine.device, std.mem.sliceAsBytes(cand_ids_host), .{
                .va = rr0.lt_cand_ids.va,
                .offset = rr0.lt_cand_ids.offset,
                .size = dk * 4,
            });
            try rr0.arena.copyOut(engine.device, std.mem.sliceAsBytes(cand_lp_host), .{
                .va = rr0.lt_cand_lp.va,
                .offset = rr0.lt_cand_lp.offset,
                .size = dk * 4,
            });
        }
        const scores_len: usize = @as(usize, depth) * (@as(usize, k_cand) + 1) * @as(usize, k_cand);
        const scores_host = try self.allocator.alloc(f32, scores_len);
        defer self.allocator.free(scores_host);
        try rr0.arena.copyOut(engine.device, std.mem.sliceAsBytes(scores_host), .{
            .va = rr0.lt_scores.va,
            .offset = rr0.lt_scores.offset,
            .size = scores_len * 4,
        });

        const rec_nodes: usize = if (self.cfg.recommended_tree_nodes >= 2)
            self.cfg.recommended_tree_nodes
        else
            litetree_mod.DEFAULT_RECOMMENDED_TREE_NODES;
        const n_nodes = @min(rec_nodes, block_w);
        return try litetree_mod.buildGreedyTreePlan(
            cand_ids_host,
            cand_lp_host,
            depth,
            k_cand,
            root_id,
            n_nodes,
            scores_host,
            litetree_mod.DEFAULT_STOCK_CANDIDATES,
        );
    }

    /// Exact lossless branching tree Pass 2 verification on Qwen4 (GDN + PLE + QSA).
    /// Because GDN and PLE evolve linear recurrent state along sequence positions, each root-to-leaf
    /// branch is verified cleanly against `draft_snap_pool` with exact B=1 numerics (matching
    /// `code_eval_qwen4.py` reference verification with zero batch-invariance drift), then the
    /// winning longest accepted branch is committed to live slot state along with its prediction carry.
    fn runLiteTreeBranchVerify(
        self: *SoloSpecRuntime,
        engine: anytype,
        sl: *types.Qwen4SeqSlot,
        ss: *SoloSpecSlotState,
        plan: *const litetree_mod.TreePlan,
        pos_before: usize,
        orig_hist_len: usize,
        block_w: usize,
        topk: usize,
        is_stoch: bool,
        req_rng: *u64,
        snap_sched: adapter_mod.StrideBankSchedule,
    ) !bool {
        _ = snap_sched;
        const w: usize = @intCast(engine.tp_world);
        const mc = &engine.w.mc;
        const vocab_size: usize = @intCast(mc.vocab_size);
        var p_nodes: [litetree_mod.MAX_TREE_NODES * litetree_mod.MAX_TREE_NODES]u32 = undefined;
        var p_offs: [litetree_mod.MAX_TREE_NODES]usize = undefined;
        var p_lens: [litetree_mod.MAX_TREE_NODES]usize = undefined;
        const n_paths = plan.extractLeafPaths(&p_nodes, &p_offs, &p_lens);
        if (n_paths == 0) return false;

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

        const need_p2p_verify = block_w * CARRY_PARTS * topk * 8;
        const use_gpu_tp_carry_verify: bool = (w > 1) and blk_tpv: {
            if (engine.tp_group) |*tpg| break :blk_tpv (need_p2p_verify <= tpg.max_bytes);
            break :blk_tpv false;
        };

        var best_acc: usize = 0;
        var best_bonus: u32 = 0;
        var best_toks: [MAX_SOLOSPEC_BLOCK]u32 = @splat(0);
        var best_carry_ids: [MAX_SOLOSPEC_BLOCK * CARRY_TOPK]u32 = @splat(self.mask_token_id);
        var best_carry_wts: [MAX_SOLOSPEC_BLOCK * CARRY_TOPK]f32 = @splat(0.0);
        var best_path_len: usize = 1;
        var found_any = false;
        var seen_nodes: u64 = 0;
        var node_preds: [litetree_mod.MAX_TREE_NODES]u32 = @splat(0);
        var branch_buf: []f32 = &.{};
        defer if (branch_buf.len > 0) self.allocator.free(branch_buf);
        if (is_stoch) {
            try self.ensureStochasticHostBuffers(vocab_size);
            try self.copyRankLogitsToHost(engine, self.draft_logits_host[0 .. block_w * vocab_size], block_w, true);
            branch_buf = try self.allocator.alloc(f32, block_w * vocab_size);
        }

        var branch_toks: [MAX_SOLOSPEC_BLOCK]u32 = undefined;
        for (0..n_paths) |bi| {
            const plen = @min(p_lens[bi], block_w);
            if (plen == 0) continue;
            for (0..plen) |si| branch_toks[si] = plan.tokens[p_nodes[p_offs[bi] + si]];

            // Restore exact pre-draft slot state (including touched k_comp blocks) before verifying branch bi.
            for (0..w) |r| {
                const rk = engine.rankAt(r);
                const rr = &self.ranks[r];
                try rr.submitPoolStateCopyEx(engine.device, rk.q, rk.k.batch_copy_u32, &rk.slots[sl.slot_idx], rr.draft_snap_pool.va, false, true, pos_before, block_w, q_pipe);
            }
            try prepareHistoryForReplay(engine.allocator, &sl.history, orig_hist_len, branch_toks[0..plen]);

            engine.batch_items[0] = .{
                .sl = sl,
                .tokens = branch_toks[0..plen],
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
                .solospec_mask_token_id = self.mask_token_id,
                .solospec_carry_topk = @intCast(topk),
                .solospec_carry_part_vals_vas = if (!is_stoch) v_cpart_v_vas else @splat(0),
                .solospec_carry_part_ids_vas = if (!is_stoch) v_cpart_i_vas else @splat(0),
                .solospec_carry_ids_vas = if (!is_stoch and (w == 1 or use_gpu_tp_carry_verify)) v_cids_vas else @splat(0),
                .solospec_carry_wts_vas = if (!is_stoch and (w == 1 or use_gpu_tp_carry_verify)) v_cwts_vas else @splat(0),
            });

            if (is_stoch) {
                try self.copyRankLogitsToHost(engine, branch_buf[0 .. plen * vocab_size], plen, false);
                for (0..plen) |si| {
                    const nid: usize = p_nodes[p_offs[bi] + si];
                    if ((seen_nodes & (@as(u64, 1) << @intCast(nid))) == 0) {
                        @memcpy(
                            self.target_logits_host[nid * vocab_size ..][0..vocab_size],
                            branch_buf[si * vocab_size ..][0..vocab_size],
                        );
                        seen_nodes |= (@as(u64, 1) << @intCast(nid));
                    }
                }
            } else {
                if (comptime @import("builtin").cpu.arch == .x86_64) asm volatile ("lfence" ::: .{ .memory = true }) else if (comptime @import("builtin").cpu.arch == .aarch64) asm volatile ("dmb ishld" ::: .{ .memory = true });
                const verify_tp_mode = try resolveTpCarryMode(
                    w,
                    use_gpu_tp_carry_verify,
                    if (engine.tp_group) |*tpg| tpg else null,
                );
                const p_ptr: [*]const u32 = @ptrCast(@alignCast(self.ranks[0].verify_preds_host.host_ptr.?));
                for (0..plen) |si| {
                    const nid: usize = p_nodes[p_offs[bi] + si];
                    if ((seen_nodes & (@as(u64, 1) << @intCast(nid))) == 0) {
                        node_preds[nid] = p_ptr[si];
                        seen_nodes |= (@as(u64, 1) << @intCast(nid));
                    }
                }
                var acc: usize = 0;
                while (acc + 1 < plen) : (acc += 1) {
                    if (p_ptr[acc] != branch_toks[1 + acc]) break;
                }
                if (!found_any or acc > best_acc) {
                    found_any = true;
                    best_acc = acc;
                    best_path_len = plen;
                    best_bonus = p_ptr[acc];
                    @memcpy(best_toks[0..plen], branch_toks[0..plen]);
                    switch (verify_tp_mode) {
                        .use_gpu_outputs => {
                            const cid_ptr: [*]const u32 = @ptrCast(@alignCast(self.ranks[0].carry_ids_host.host_ptr.?));
                            const cwt_ptr: [*]const f32 = @ptrCast(@alignCast(self.ranks[0].carry_wts_host.host_ptr.?));
                            @memcpy(best_carry_ids[0 .. plen * CARRY_TOPK], cid_ptr[0 .. plen * CARRY_TOPK]);
                            @memcpy(best_carry_wts[0 .. plen * CARRY_TOPK], cwt_ptr[0 .. plen * CARRY_TOPK]);
                        },
                        .host_merge => {
                            try self.mergeTpPartArgmax(engine, plen, topk, null, &best_carry_ids, &best_carry_wts);
                        },
                    }
                }
            }
        }

        if (is_stoch) {
            const outcome = try litetree_mod.verifyTreeStochastic(
                engine.allocator,
                &self.verify_scratch,
                plan,
                self.draft_logits_host[vocab_size .. block_w * vocab_size],
                self.target_logits_host[0 .. plan.n_nodes * vocab_size],
                vocab_size,
                mc.final_logit_softcapping,
                @floatCast(sl.sampling.temperature),
                sl.sampling.top_k,
                @floatCast(sl.sampling.top_p),
                self.mask_token_id,
                req_rng,
            );
            best_acc = outcome.n_accepted;
            best_bonus = outcome.bonus_or_fix_tok;
            // Reconstruct accepted root-to-node path tokens.
            var rev_toks: [MAX_SOLOSPEC_BLOCK]u32 = undefined;
            var rlen: usize = 0;
            var cur: i32 = @intCast(outcome.accepted_node);
            while (cur >= 0 and rlen < MAX_SOLOSPEC_BLOCK) {
                rev_toks[rlen] = plan.tokens[@intCast(cur)];
                rlen += 1;
                cur = plan.parents[@intCast(cur)];
            }
            for (0..rlen) |si| best_toks[si] = rev_toks[rlen - 1 - si];
            best_path_len = rlen;
            extractCarryFromLogitsHost(
                self.target_logits_host[outcome.accepted_node * vocab_size ..][0..vocab_size],
                1,
                vocab_size,
                mc.final_logit_softcapping,
                self.mask_token_id,
                topk,
                &best_carry_ids,
                &best_carry_wts,
            );
        } else {
            const g_out = litetree_mod.verifyTreeGreedy(plan, node_preds[0..plan.n_nodes]);
            _ = g_out;
        }

        const commit_n = best_acc + 1;
        engine.total_spec_steps += 1;
        engine.total_spec_proposed += @max(plan.n_nodes -| 1, best_path_len -| 1);
        engine.total_spec_accepted += best_acc;

        // Shift winning branch's unverified rows into prediction carry.
        const next_carry_len = if (best_path_len > commit_n + 1) (best_path_len - commit_n - 1) else 0;
        ss.has_carry = (next_carry_len > 0);
        ss.carry_len = next_carry_len;
        if (next_carry_len > 0) {
            const src_row_start = commit_n * CARRY_TOPK;
            const elem_cnt = next_carry_len * CARRY_TOPK;
            @memcpy(ss.carry_ids[0..elem_cnt], best_carry_ids[src_row_start .. src_row_start + elem_cnt]);
            @memcpy(ss.carry_wts[0..elem_cnt], best_carry_wts[src_row_start .. src_row_start + elem_cnt]);
        }

        // Sync live slot state strictly to winning prefix `best_toks[0..commit_n]`.
        for (0..w) |r| {
            const rk = engine.rankAt(r);
            const rr = &self.ranks[r];
            try rr.submitPoolStateCopyEx(engine.device, rk.q, rk.k.batch_copy_u32, &rk.slots[sl.slot_idx], rr.draft_snap_pool.va, false, true, pos_before, block_w, q_pipe);
            try engine.device.submitBarrier(rk.q, &.{}, rk.sig);
        }
        for (0..w) |r| {
            const rk = engine.rankAt(r);
            try engine.device.waitSignal(rk.q, rk.sig, 10_000_000_000);
        }
        engine.truncateSequenceAllRanks(sl.slot_idx, pos_before);
        if (commit_n > 0) {
            try prepareHistoryForReplay(engine.allocator, &sl.history, orig_hist_len, best_toks[0..commit_n]);
            defer sl.history.items.len = orig_hist_len;
            engine.batch_items[0] = .{
                .sl = sl,
                .tokens = best_toks[0..commit_n],
                .pos_start = @intCast(pos_before),
                .do_sample = false,
                .sampling = sl.sampling,
            };
            var dummy_out: [1]u32 = .{0};
            try engine.forwardBatch(engine.batch_items[0..1], &dummy_out);
        } else {
            sl.history.items.len = orig_hist_len;
        }

        sl.processed_pos = pos_before + commit_n;
        engine.total_decode_steps += commit_n;

        var emit_toks: [MAX_SOLOSPEC_BLOCK]u32 = undefined;
        @memcpy(emit_toks[0..best_acc], best_toks[1 .. 1 + best_acc]);
        emit_toks[best_acc] = best_bonus;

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
};

/// Copy winning degenerate LiteTree chain tokens into draft proposals (greedy path only).
pub fn applyDegenerateChainTokens(draft_toks: []u32, plan: *const litetree_mod.TreePlan) void {
    const clen = @min(plan.n_nodes -| 1, draft_toks.len);
    for (0..clen) |di| draft_toks[di] = plan.tokens[1 + di];
}

/// Only run single-stream SoloSpec when the engine has exactly one active request
/// (no concurrent decode batch, no active prefill masked by alternating strict turns,
/// and no queued requests waiting behind a single slot).
pub fn shouldRunSoloSpecStep(
    n_decode: usize,
    strict_bg_dec: usize,
    pf_toks_this_step: usize,
    active_slots: usize,
    waiting_len: usize,
) bool {
    return n_decode == 1 and
        strict_bg_dec == 1 and
        pf_toks_this_step == 0 and
        active_slots == 1 and
        waiting_len == 0;
}

pub const TpCarryMode = enum { use_gpu_outputs, host_merge };

pub fn resolveTpCarryMode(w: usize, use_gpu_tp_carry: bool, tpg_opt: anytype) !TpCarryMode {
    if (w <= 1) return .use_gpu_outputs;
    if (tpg_opt) |tpg| try tpg.checkAbort();
    return if (use_gpu_tp_carry) .use_gpu_outputs else .host_merge;
}

pub fn isBankedVerifyEligibleForConfig(
    has_expert_pager: bool,
    has_qsa_ws: bool,
    num_ple_layers: usize,
    ple_conv_kernel_size: u32,
    ngram_size: u32,
    indexer_compress_ratio: u32,
) bool {
    return !has_expert_pager and
        !has_qsa_ws and
        (num_ple_layers == 0 or (ple_conv_kernel_size -| 1) * @max(@as(u32, 1), ngram_size) <= 16) and
        indexer_compress_ratio <= 16;
}

/// Ensures `history` holds `[0..orig_hist_len) ++ replay_tokens[1..]` for a replay
/// `forwardBatch(tokens = replay_tokens, pos_start = orig_hist_len - 1)` so PLE n-gram
/// lookup never hits `error.OutOfBounds` when `replay_tokens.len >= 2`.
pub fn prepareHistoryForReplay(
    allocator: std.mem.Allocator,
    history: *std.ArrayList(u32),
    orig_hist_len: usize,
    replay_tokens: []const u32,
) !void {
    if (orig_hist_len > history.items.len) return error.InvalidHistoryLength;
    history.items.len = orig_hist_len;
    if (replay_tokens.len > 1) {
        try history.appendSlice(allocator, replay_tokens[1..]);
    }
}

pub const KcompSnapRange = struct {
    blk_start: usize,
    tensor_off: usize,
    copy_bytes: usize,
};

pub fn computeKcompSnapRange(
    pos_start: usize,
    span_len: usize,
    compress_ratio: u32,
    row_bytes: usize,
    tensor_bytes: usize,
    slot_bytes: usize,
) ?KcompSnapRange {
    if (span_len == 0 or compress_ratio == 0 or row_bytes == 0 or tensor_bytes == 0 or slot_bytes == 0) return null;
    const r: usize = @intCast(compress_ratio);
    const blk0: usize = pos_start / r;
    const blk1: usize = (pos_start + span_len - 1) / r;
    const tensor_off: usize = blk0 * row_bytes;
    if (tensor_off >= tensor_bytes) return null;
    const raw_bytes: usize = (blk1 - blk0 + 1) * row_bytes;
    const copy_bytes: usize = @min(raw_bytes, @min(tensor_bytes - tensor_off, slot_bytes));
    if (copy_bytes == 0 or (copy_bytes % 4) != 0) return null;
    return .{ .blk_start = blk0, .tensor_off = tensor_off, .copy_bytes = copy_bytes };
}

pub const KcompRestoreSlice = struct {
    tensor_off: usize,
    snap_rel_off: usize,
    copy_bytes: usize,
};

pub fn computeKcompRestoreSlice(
    saved_blk_start: usize,
    saved_bytes: usize,
    dirty_pos_start: usize,
    dirty_end_excl: usize,
    compress_ratio: u32,
    row_bytes: usize,
    tensor_bytes: usize,
) ?KcompRestoreSlice {
    if (saved_bytes == 0 or dirty_end_excl <= dirty_pos_start or compress_ratio == 0 or row_bytes == 0) return null;
    const r: usize = @intCast(compress_ratio);
    const d_blk0: usize = dirty_pos_start / r;
    const d_blk1: usize = (dirty_end_excl - 1) / r;
    const saved_end_blk: usize = saved_blk_start + (saved_bytes / row_bytes);
    const lo: usize = @max(saved_blk_start, d_blk0);
    const hi_excl: usize = @min(saved_end_blk, d_blk1 + 1);
    if (lo >= hi_excl) return null;
    const tensor_off: usize = lo * row_bytes;
    if (tensor_off >= tensor_bytes) return null;
    const snap_rel_off: usize = (lo - saved_blk_start) * row_bytes;
    const copy_bytes: usize = @min((hi_excl - lo) * row_bytes, tensor_bytes - tensor_off);
    if (copy_bytes == 0 or (copy_bytes % 4) != 0) return null;
    return .{ .tensor_off = tensor_off, .snap_rel_off = snap_rel_off, .copy_bytes = copy_bytes };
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

test "prepareHistoryForReplay maintains PLE ngram bounds for commit_n >= 1" {
    const ngram = @import("ngram.zig");
    var history: std.ArrayList(u32) = .empty;
    defer history.deinit(std.testing.allocator);

    // Simulate pt=0 (prompt has anchor token 10), stale draft padding [99, 98, 97] appended during Pass 1.
    try history.append(std.testing.allocator, 10);
    const orig_hist_len = history.items.len;
    const pos_before = orig_hist_len - 1;
    try history.appendSlice(std.testing.allocator, &.{ 99, 98, 97 });

    const mults = [_]i64{ 17, 31, 53 };
    const vocabs = [_]i64{ 101, 103, 107, 109 };
    const offs = [_]i64{ 0, 101, 204, 311 };
    var out_rids: [64]u64 = undefined;

    // Reproducing the old crash: truncating to orig_hist_len before commit_n=2 fails with OutOfBounds.
    history.items.len = orig_hist_len;
    try std.testing.expectError(
        error.OutOfBounds,
        ngram.computeNgramRowIdsFromHistory(history.items, pos_before, 2, 0, 3, 2, &mults, &vocabs, &offs, out_rids[0..8]),
    );

    // Fixed invariant across commit_n = 1, 2, 5, 16: replay tokens [1..] are present during forwardBatch,
    // and caller defers reset back to orig_hist_len afterwards.
    const best_toks = [_]u32{ 10, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35 };
    for ([_]usize{ 1, 2, 5, 16 }) |commit_n| {
        try prepareHistoryForReplay(std.testing.allocator, &history, orig_hist_len, best_toks[0..commit_n]);
        try std.testing.expectEqual(orig_hist_len + commit_n - 1, history.items.len);
        try std.testing.expectEqualSlices(u32, best_toks[1..commit_n], history.items[orig_hist_len..]);
        try ngram.computeNgramRowIdsFromHistory(
            history.items,
            pos_before,
            commit_n,
            0,
            3,
            2,
            &mults,
            &vocabs,
            &offs,
            out_rids[0 .. commit_n * 4],
        );
        history.items.len = orig_hist_len;
    }

    try std.testing.expectError(error.InvalidHistoryLength, prepareHistoryForReplay(std.testing.allocator, &history, orig_hist_len + 1, best_toks[0..2]));
}

test "computeKcompSnapRange and computeKcompRestoreSlice cover aligned, unaligned, and partial rollbacks" {
    const row_bytes: usize = 128 * 2; // 256 B
    const tensor_bytes: usize = 1024 * row_bytes;
    const slot_bytes: usize = 9 * row_bytes;

    // Unaligned block start pos=34, span=8 -> covers pos 34..41 -> blocks 8, 9, 10 (3 rows = 768 B).
    const kr = computeKcompSnapRange(34, 8, 4, row_bytes, tensor_bytes, slot_bytes).?;
    try std.testing.expectEqual(@as(usize, 8), kr.blk_start);
    try std.testing.expectEqual(@as(usize, 8 * row_bytes), kr.tensor_off);
    try std.testing.expectEqual(@as(usize, 3 * row_bytes), kr.copy_bytes);

    // Partial commit of 2 tokens (34, 35) leaves pos 36..41 dirty -> restore blocks 9, 10 only.
    const rs_partial = computeKcompRestoreSlice(kr.blk_start, kr.copy_bytes, 36, 42, 4, row_bytes, tensor_bytes).?;
    try std.testing.expectEqual(@as(usize, 9 * row_bytes), rs_partial.tensor_off);
    try std.testing.expectEqual(@as(usize, 1 * row_bytes), rs_partial.snap_rel_off);
    try std.testing.expectEqual(@as(usize, 2 * row_bytes), rs_partial.copy_bytes);

    // Partial commit of 1 token (34) leaves pos 35..41 dirty -> block 8 may have been overwritten if end crossed 35, restore 8, 9, 10.
    const rs_one = computeKcompRestoreSlice(kr.blk_start, kr.copy_bytes, 35, 42, 4, row_bytes, tensor_bytes).?;
    try std.testing.expectEqual(@as(usize, 8 * row_bytes), rs_one.tensor_off);
    try std.testing.expectEqual(@as(usize, 0), rs_one.snap_rel_off);
    try std.testing.expectEqual(@as(usize, 3 * row_bytes), rs_one.copy_bytes);

    // Full commit (empty dirty range) restores nothing.
    try std.testing.expect(computeKcompRestoreSlice(kr.blk_start, kr.copy_bytes, 42, 42, 4, row_bytes, tensor_bytes) == null);
    // Degenerate compress_ratio=0 or out-of-bounds offset safely returns null.
    try std.testing.expect(computeKcompSnapRange(0, 8, 0, row_bytes, tensor_bytes, slot_bytes) == null);
    try std.testing.expect(computeKcompSnapRange(4096, 8, 4, row_bytes, tensor_bytes, slot_bytes) == null);

    // Banked verify eligibility helper matches Qwen4-35B-A3B constraints.
    try std.testing.expect(isBankedVerifyEligibleForConfig(false, false, 4, 4, 3, 4));
    try std.testing.expect(!isBankedVerifyEligibleForConfig(true, false, 4, 4, 3, 4));
    try std.testing.expect(!isBankedVerifyEligibleForConfig(false, true, 4, 4, 3, 4));
    try std.testing.expect(!isBankedVerifyEligibleForConfig(false, false, 4, 8, 3, 4));
    try std.testing.expect(!isBankedVerifyEligibleForConfig(false, false, 4, 4, 3, 32));
}

test "shouldRunSoloSpecStep bypasses concurrent batches, hidden prefills, and queued waiters" {
    try std.testing.expect(shouldRunSoloSpecStep(1, 1, 0, 1, 0));
    // Bypass batched decode (c >= 2)
    try std.testing.expect(!shouldRunSoloSpecStep(2, 2, 0, 2, 0));
    try std.testing.expect(!shouldRunSoloSpecStep(4, 4, 0, 4, 0));
    // Bypass when another slot is prefilling even if strict alternating zeroed pf_toks_this_step
    try std.testing.expect(!shouldRunSoloSpecStep(1, 1, 0, 2, 0));
    try std.testing.expect(!shouldRunSoloSpecStep(1, 2, 0, 2, 0));
    // Bypass when prefill tokens are active in this step
    try std.testing.expect(!shouldRunSoloSpecStep(1, 1, 64, 1, 0));
    // Bypass when requests are queued behind a single slot (e.g., max_seqs=1 C4_4K)
    try std.testing.expect(!shouldRunSoloSpecStep(1, 1, 0, 1, 3));
    // Bypass when no decode token is scheduled
    try std.testing.expect(!shouldRunSoloSpecStep(0, 0, 0, 1, 0));
}

test "applyDegenerateChainTokens replaces greedy proposals only within draft capacity" {
    var plan = litetree_mod.TreePlan{};
    plan.n_nodes = 4;
    plan.tokens[0] = 10;
    plan.tokens[1] = 20;
    plan.tokens[2] = 30;
    plan.tokens[3] = 40;
    var draft = [_]u32{ 1, 2, 3, 4 };
    applyDegenerateChainTokens(draft[0..2], &plan);
    try std.testing.expectEqualSlices(u32, &.{ 20, 30, 3, 4 }, &draft);
}
