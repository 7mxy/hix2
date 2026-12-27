//! Shared Qwen4 speculative decoding helpers reused across MTP, DFlash-2, and SoloSpec.

const std = @import("std");
const abi = @import("abi");
const arena_mod = @import("../../mem/arena.zig");
const RadixMod = @import("../../mem/radix_tree.zig");
const KvPagerMod = @import("../../mem/kv_pager.zig");
const types = @import("types.zig");
const megakernel = @import("megakernel.zig");

pub const VerifyIoVas = struct {
    preds_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0),
    final_h_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0),
    logits_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0),
    argmax_part_val_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0),
    argmax_part_idx_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0),
    tp_val_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0),
    tp_idx_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0),
};

/// Collects per-rank verify output buffer VAs for `forwardBatchVerify`.
pub fn fillVerifyIoVas(ranks: anytype, w: usize, comptime check_host_ptr: bool) VerifyIoVas {
    var io: VerifyIoVas = .{};
    for (0..w) |r| {
        const rr = &ranks[r];
        io.preds_vas[r] = if (r == 0 and (!check_host_ptr or rr.verify_preds_host.host_ptr != null))
            rr.verify_preds_host.va
        else
            rr.verify_preds.va;
        io.final_h_vas[r] = rr.verify_final_h.va;
        io.logits_vas[r] = rr.verify_logits.va;
        io.argmax_part_val_vas[r] = rr.verify_argmax_val.va;
        io.argmax_part_idx_vas[r] = rr.verify_argmax_idx.va;
        io.tp_val_vas[r] = rr.verify_tp_val.va;
        io.tp_idx_vas[r] = rr.verify_tp_idx.va;
    }
    return io;
}

/// Ensures KV pager budget and mapped blocks for `[pos_before, pos_before + n_tokens)`.
/// When `always_ensure_range` is false, `ensureRangeAllRanks` is only invoked if `need > 0`
/// (preserving Qwen4 MTP's exact existing behavior).
pub fn ensureKvBudgetForRange(
    engine: anytype,
    sl_idx: usize,
    pos_before: usize,
    n_tokens: usize,
    comptime always_ensure_range: bool,
) !bool {
    if (engine.kv_pager) |_| {
        const cur_blks = (pos_before + RadixMod.BLOCK_SIZE - 1) / RadixMod.BLOCK_SIZE;
        const end_blks = (pos_before + n_tokens + RadixMod.BLOCK_SIZE - 1) / RadixMod.BLOCK_SIZE;
        const need = end_blks -| cur_blks;
        if (need > 0) {
            const ok = try engine.ensureKvBudgetForSlot(need, sl_idx);
            if (!ok) return false;
            if (!always_ensure_range) try engine.ensureRangeAllRanks(sl_idx, pos_before, n_tokens);
        }
        if (always_ensure_range) try engine.ensureRangeAllRanks(sl_idx, pos_before, n_tokens);
    }
    return true;
}

/// Populates per-slot, per-layer state VAs for Qwen4 banked verify megakernel execution.
pub fn populateVerifyBankLayerStates(
    snap_pools: []const arena_mod.VramSlice,
    slots: []const types.Qwen4SeqSlot,
    layers: []const types.LayerWeights,
    bank: u8,
    kv_pager_opt: *const ?KvPagerMod.KvPager,
    out: []megakernel.SlotLayerStateInput,
) void {
    const num_layers = layers.len;
    std.debug.assert(out.len == slots.len * num_layers);
    std.debug.assert(bank == 0 or bank - 1 < snap_pools.len);
    if (bank == 0) {
        for (slots, 0..) |*sl, si| {
            for (layers, 0..) |*lw, l| {
                const is_qsa = (lw.attn == .qsa);
                const bt_va: u64 = if (is_qsa) blk: {
                    if (kv_pager_opt.*) |*kp| {
                        const max_blks: u64 = kp.maxLogicalBlocksForLayer(lw.sub_idx);
                        break :blk kp.block_table_slices[lw.sub_idx].va + @as(u64, sl.slot_idx) * max_blks * 4;
                    }
                    break :blk 0;
                } else 0;
                out[si * num_layers + l] = .{
                    .ple_conv_state_va = if (lw.ple != null) sl.ple_conv_state[lw.ple_idx].va else 0,
                    .gdn_conv_state_va = if (!is_qsa) sl.gdn_conv_state[lw.sub_idx].va else 0,
                    .gdn_rec_state_va = if (!is_qsa) sl.gdn_rec_state[lw.sub_idx].va else 0,
                    .qsa_block_table_va = bt_va,
                    .qsa_idx_k_ring_va = if (is_qsa) sl.qsa_idx_k_ring[lw.sub_idx].va else 0,
                    .qsa_idx_k_comp_va = if (is_qsa) sl.qsa_idx_k_comp[lw.sub_idx].va else 0,
                };
            }
        }
        return;
    }

    const pool_va = snap_pools[bank - 1].va;
    const ref_sl = &slots[0];
    var cur_off: usize = 0;
    const ple_off: usize = cur_off;
    for (ref_sl.ple_conv_state) |s| cur_off += std.mem.alignForward(usize, s.size, 256);
    const gdn_conv_off: usize = cur_off;
    for (ref_sl.gdn_conv_state) |s| cur_off += std.mem.alignForward(usize, s.size, 256);
    const gdn_rec_off: usize = cur_off;
    for (ref_sl.gdn_rec_state) |s| cur_off += std.mem.alignForward(usize, s.size, 256);
    const qsa_ring_off: usize = cur_off;

    for (slots, 0..) |*sl, si| {
        for (layers, 0..) |*lw, l| {
            const is_qsa = (lw.attn == .qsa);
            const bt_va: u64 = if (is_qsa) blk: {
                if (kv_pager_opt.*) |*kp| {
                    const max_blks: u64 = kp.maxLogicalBlocksForLayer(lw.sub_idx);
                    break :blk kp.block_table_slices[lw.sub_idx].va + @as(u64, sl.slot_idx) * max_blks * 4;
                }
                break :blk 0;
            } else 0;
            out[si * num_layers + l] = .{
                .ple_conv_state_va = if (lw.ple != null) blk: {
                    var o = ple_off;
                    for (ref_sl.ple_conv_state[0..lw.ple_idx]) |s| o += std.mem.alignForward(usize, s.size, 256);
                    break :blk pool_va + o;
                } else 0,
                .gdn_conv_state_va = if (!is_qsa) blk: {
                    var o = gdn_conv_off;
                    for (ref_sl.gdn_conv_state[0..lw.sub_idx]) |s| o += std.mem.alignForward(usize, s.size, 256);
                    break :blk pool_va + o;
                } else 0,
                .gdn_rec_state_va = if (!is_qsa) blk: {
                    var o = gdn_rec_off;
                    for (ref_sl.gdn_rec_state[0..lw.sub_idx]) |s| o += std.mem.alignForward(usize, s.size, 256);
                    break :blk pool_va + o;
                } else 0,
                .qsa_block_table_va = bt_va,
                .qsa_idx_k_ring_va = if (is_qsa) blk: {
                    var o = qsa_ring_off;
                    for (ref_sl.qsa_idx_k_ring[0..lw.sub_idx]) |s| o += std.mem.alignForward(usize, s.size, 256);
                    break :blk pool_va + o;
                } else 0,
                .qsa_idx_k_comp_va = if (is_qsa) sl.qsa_idx_k_comp[lw.sub_idx].va else 0,
            };
        }
    }
}
