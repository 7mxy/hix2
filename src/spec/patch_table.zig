const std = @import("std");
const abi = @import("abi");
const aql_graph = @import("../hal/aql_graph.zig");

/// Records all graph-mutable speculator patch slots for a `Hix2SpecVerifyDesc`
/// captured at the current `graph.last_ka_off`.
pub fn recordVerifyDescPatches(graph: *aql_graph.AqlGraph, seq_idx: u16) !void {
    try graph.recordPatch(seq_idx, @offsetOf(abi.Hix2SpecVerifyDesc, "block_mask_va"), .spec_block_mask_va_u64);
    try graph.recordPatch(seq_idx, @offsetOf(abi.Hix2SpecVerifyDesc, "seed"), .spec_seed_u64);
    try graph.recordPatch(seq_idx, @offsetOf(abi.Hix2SpecVerifyDesc, "active_k"), .spec_active_k_u32);
    try graph.recordPatch(seq_idx, @offsetOf(abi.Hix2SpecVerifyDesc, "anchor_tok"), .spec_anchor_tok_u32);
    try graph.recordPatch(seq_idx, @offsetOf(abi.Hix2SpecVerifyDesc, "base_bank"), .spec_bank_idx_u32);
}

/// Records the graph-mutable fallback bank patch slot for a `Hix2SpecRollbackDesc`
/// captured at the current `graph.last_ka_off`.
pub fn recordRollbackDescPatches(graph: *aql_graph.AqlGraph, seq_idx: u16) !void {
    try graph.recordPatch(seq_idx, @offsetOf(abi.Hix2SpecRollbackDesc, "fallback_bank"), .spec_bank_idx_u32);
}

pub const SpecStepPatchArgs = struct {
    anchor_tok: u32,
    seed: u64,
    active_k: u32,
    bank_idx: u32,
    block_mask_va: ?u64 = null,
};

/// Builds a `PatchSlot` slice referencing `Hix2SpecVerifyDesc` fields at `base_off`
/// without needing a live GPU `AqlGraph` (useful for tests & offline tooling).
pub fn verifyDescPatchSlots(base_off: u32, seq_idx: u16) [5]aql_graph.PatchSlot {
    return .{
        .{ .kernarg_off = base_off + @offsetOf(abi.Hix2SpecVerifyDesc, "block_mask_va"), .seq_idx = seq_idx, .kind = .spec_block_mask_va_u64 },
        .{ .kernarg_off = base_off + @offsetOf(abi.Hix2SpecVerifyDesc, "seed"), .seq_idx = seq_idx, .kind = .spec_seed_u64 },
        .{ .kernarg_off = base_off + @offsetOf(abi.Hix2SpecVerifyDesc, "active_k"), .seq_idx = seq_idx, .kind = .spec_active_k_u32 },
        .{ .kernarg_off = base_off + @offsetOf(abi.Hix2SpecVerifyDesc, "anchor_tok"), .seq_idx = seq_idx, .kind = .spec_anchor_tok_u32 },
        .{ .kernarg_off = base_off + @offsetOf(abi.Hix2SpecVerifyDesc, "base_bank"), .seq_idx = seq_idx, .kind = .spec_bank_idx_u32 },
    };
}

pub fn rollbackDescPatchSlot(base_off: u32, seq_idx: u16) aql_graph.PatchSlot {
    return .{
        .kernarg_off = base_off + @offsetOf(abi.Hix2SpecRollbackDesc, "fallback_bank"),
        .seq_idx = seq_idx,
        .kind = .spec_bank_idx_u32,
    };
}

pub fn applyStepPatchToSlice(
    hp: [*]u8,
    patches: []const aql_graph.PatchSlot,
    args: SpecStepPatchArgs,
) void {
    if (patches.len == 0) return;
    for (patches) |slot| {
        switch (slot.kind) {
            .spec_anchor_tok_u32 => std.mem.writeInt(u32, hp[slot.kernarg_off..][0..4], args.anchor_tok, .little),
            .spec_seed_u64 => std.mem.writeInt(u64, hp[slot.kernarg_off..][0..8], args.seed, .little),
            .spec_block_mask_va_u64 => {
                if (args.block_mask_va) |va| {
                    std.mem.writeInt(u64, hp[slot.kernarg_off..][0..8], va, .little);
                }
            },
            .spec_active_k_u32 => std.mem.writeInt(u32, hp[slot.kernarg_off..][0..4], args.active_k, .little),
            .spec_bank_idx_u32 => std.mem.writeInt(u32, hp[slot.kernarg_off..][0..4], args.bank_idx, .little),
            else => {},
        }
    }
    if (@import("builtin").cpu.arch == .x86_64) {
        asm volatile ("sfence" ::: .{ .memory = true });
    } else {
        asm volatile ("" ::: .{ .memory = true });
    }
}

test "patch_table updates Hix2SpecVerifyDesc and Hix2SpecRollbackDesc in place" {
    var ka: [256]u8 align(16) = @splat(0);
    const v_off: u32 = 0;
    const r_off: u32 = 128;
    const v_slots = verifyDescPatchSlots(v_off, 0);
    const r_slot = rollbackDescPatchSlot(r_off, 0);
    const all_slots = v_slots ++ [_]aql_graph.PatchSlot{r_slot};

    applyStepPatchToSlice(&ka, &all_slots, .{
        .anchor_tok = 151643,
        .seed = 0x1122_3344_5566_7788,
        .active_k = 4,
        .bank_idx = 3,
        .block_mask_va = 0x8000_0000_0000_1000,
    });

    const vdesc: *const abi.Hix2SpecVerifyDesc = @ptrCast(@alignCast(&ka[v_off]));
    const rdesc: *const abi.Hix2SpecRollbackDesc = @ptrCast(@alignCast(&ka[r_off]));
    try std.testing.expectEqual(@as(u32, 151643), vdesc.anchor_tok);
    try std.testing.expectEqual(@as(u64, 0x1122_3344_5566_7788), vdesc.seed);
    try std.testing.expectEqual(@as(u32, 4), vdesc.active_k);
    try std.testing.expectEqual(@as(u32, 3), vdesc.base_bank);
    try std.testing.expectEqual(@as(u64, 0x8000_0000_0000_1000), vdesc.block_mask_va);
    try std.testing.expectEqual(@as(u32, 3), rdesc.fallback_bank);
}

test "patch_table applies scalar step args for nonzero seq_idx slots" {
    var ka: [256]u8 align(16) = @splat(0);
    const v_off: u32 = 0;
    const r_off: u32 = 128;
    const v_slots = verifyDescPatchSlots(v_off, 3);
    const r_slot = rollbackDescPatchSlot(r_off, 3);
    const all_slots = v_slots ++ [_]aql_graph.PatchSlot{r_slot};

    applyStepPatchToSlice(&ka, &all_slots, .{
        .anchor_tok = 42,
        .seed = 0xDEAD_BEEF_CAFE_BABE,
        .active_k = 6,
        .bank_idx = 2,
        .block_mask_va = 0x9000_0000_0000_2000,
    });

    const vdesc: *const abi.Hix2SpecVerifyDesc = @ptrCast(@alignCast(&ka[v_off]));
    const rdesc: *const abi.Hix2SpecRollbackDesc = @ptrCast(@alignCast(&ka[r_off]));
    try std.testing.expectEqual(@as(u32, 42), vdesc.anchor_tok);
    try std.testing.expectEqual(@as(u64, 0xDEAD_BEEF_CAFE_BABE), vdesc.seed);
    try std.testing.expectEqual(@as(u32, 6), vdesc.active_k);
    try std.testing.expectEqual(@as(u32, 2), vdesc.base_bank);
    try std.testing.expectEqual(@as(u64, 0x9000_0000_0000_2000), vdesc.block_mask_va);
    try std.testing.expectEqual(@as(u32, 2), rdesc.fallback_bank);
}
