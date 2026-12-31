//! Process-local defaults for an explicitly requested Linux V620 serve preset.
const std = @import("std");

pub const name = "ds41-fitq2-v620-tp4";
pub const Mode = enum { off, c1, c2, c4 };
// Set once in main, before workers start. CLI parsing alone has no global side effects.
pub var active: Mode = .off;
// Set once in serveDeepSeek41 when all 4 GPUs share one upstream PCIe switch and root port.
pub var symmetric_pcie: bool = false;

pub fn parse(value: []const u8) ?Mode {
    if (std.mem.eql(u8, value, name)) return .c4;
    if (std.mem.eql(u8, value, name ++ "-c1")) return .c1;
    if (std.mem.eql(u8, value, name ++ "-c2")) return .c2;
    if (std.mem.eql(u8, value, name ++ "-c4")) return .c4;
    return null;
}

const defaults = std.StaticStringMap([]const u8).initComptime(.{
    .{ "HIX2_P2P_HIER_PREFILL_MODE", "raw" },
    .{ "HIX2_DS41_FITQ2_GROUPED_PREFILL", "1" },
    .{ "HIX2_DS41_FITQ2_STAGE_PREFILL", "1" },
    .{ "HIX2_DS41_FITQ2_DECODE_STAGE", "1" },
    .{ "HIX2_DS41_FITQ2_HOT_LOAN", "1" },
    .{ "HIX2_DS41_FITQ2_OVERLAP_STAGE", "1" },
    .{ "HIX2_DS41_FITQ2_COMPACT_RESIDENCY", "1" },
    .{ "HIX2_DS41_FITQ2_GROUPED_VERIFY", "1" },
    .{ "HIX2_DS41_TRIM_DRAFT_SCORE", "1" },
    .{ "HIX2_DS41_FITQ2_CACHED_HOST", "1" },
    .{ "HIX2_DS41_FITQ2_DECODE_MAILBOX", "1" },
    .{ "HIX2_DS41_FITQ2_WIDE_LOAN", "1" },
    .{ "HIX2_DS41_FITQ2_COMPACT_GROUPS", "1" },
    .{ "HIX2_DS41_FITQ2_FLEX_SLOTS", "24" },
    .{ "HIX2_DS41_FITQ2_REUSE8", "1" },
    .{ "HIX2_DS41_FITQ2_GRID24", "1" },
    .{ "HIX2_DS41_FITQ2_EXPERT_TP2", "1" },
    .{ "HIX2_DS41_FITQ2_ASYM_PAIRS", "1" },
    .{ "HIX2_DS41_FITQ2_BANK_CREDIT", "1" },
    .{ "HIX2_DS41_FITQ2_PACK_LOAN", "1" },
    .{ "HIX2_DS41_FITQ2_TAIL_CONE", "1" },
    .{ "HIX2_DS41_FITQ2_PREFILL_TILE", "64x128" },
    .{ "HIX2_DS41_FITQ2_FREQUENCY", "1" },
    .{ "HIX2_DS41_FITQ2_JOINT24", "1" },
    .{ "HIX2_DS41_FITQ2_READ_AHEAD", "1" },
    .{ "HIX2_DS41_FITQ2_MISS_IDS", "1" },
    .{ "HIX2_DS41_FITQ2_TILE_VERIFY", "1" },
    .{ "HIX2_DS41_FITQ2_JOINT16", "1" },
    .{ "HIX2_DS41_FITQ2_DRAFT_BATCH", "1" },
    .{ "HIX2_DS41_FITQ2_JOINT_MLA", "1" },
    .{ "HIX2_DS41_FITQ2_VERIFY_PIPE", "1" },
    .{ "HIX2_DS41_FITQ2_SHARED_TAIL", "1" },
    .{ "HIX2_DS41_FITQ2_DRAIN", "1" },
    .{ "HIX2_DS41_FITQ2_ROPE_BATCH", "1" },
    .{ "HIX2_DS41_FITQ2_SOLO_INDEX", "1" },
    .{ "HIX2_DS41_FITQ2_KEEP_HOT", "1" },
    .{ "HIX2_DS41_FITQ2_PACK_HOT", "24" },
    .{ "HIX2_DS41_FITQ2_INDEX_SCRATCH", "1" },
    .{ "HIX2_DS41_FITQ2_FUSE_ONESHOT", "1" },
    .{ "HIX2_DS41_FITQ2_FUSE_WIDE", "1" },
});

pub fn fallback(mode: Mode, key: [*:0]const u8) ?[]const u8 {
    if (mode == .off) return null;
    const k = std.mem.span(key);
    if (symmetric_pcie and (std.mem.eql(u8, k, "HIX2_DS41_FITQ2_ASYM_PAIRS") or
        std.mem.eql(u8, k, "HIX2_DS41_FITQ2_DECODE_MAILBOX"))) return "0";
    return defaults.get(k);
}

pub const Overrides = struct {
    sdma: bool = false,
    utilization: bool = false,
    slots: bool = false,

    pub fn remember(self: *Overrides, flag: []const u8) void {
        if (std.mem.eql(u8, flag, "--sdma") or std.mem.eql(u8, flag, "--no-sdma")) self.sdma = true;
        if (std.mem.eql(u8, flag, "--gpu-memory-utilization")) self.utilization = true;
        if (std.mem.eql(u8, flag, "--max-active-seqs")) self.slots = true;
    }

    pub fn apply(self: Overrides, c: anytype, out: anytype) !void {
        if (c.fitq2_preset == .off) return;
        if (c.backend_kind != .kfd_aql or c.pp_world != 1 or (c.tp_world_opt orelse 4) != 4) {
            try out.print("The V620 TP4 preset requires KFD, --tp 4 and --pp 1.\n", .{});
            return error.InvalidArgs;
        }
        const is_dspine2 = c.speculator_mode == .dspine2 and c.draft_model_spec != null;
        if (!is_dspine2 and ((c.speculator_mode != .auto and c.speculator_mode != .dspark) or c.mtp_model_spec == null)) {
            try out.print("The V620 TP4 preset requires --mtp-model with a DSpark companion (or --speculator dspine2 --draft-model <dir>).\n", .{});
            return error.InvalidArgs;
        }
        c.tp_world_opt = 4;
        if (c.gpus_csv == null) c.gpus_csv = "0,1,2,3";
        if (c.max_seq_len_opt == null) c.max_seq_len_opt = 262144;
        if (!is_dspine2 and c.moe_offload_pct == null) c.moe_offload_pct = 79;
        if (c.prefill_chunk_opt == null) c.prefill_chunk_opt = 4096;
        if (c.host_embed_opt == null) c.host_embed_opt = true;
        if (!self.sdma) c.sdma_enabled = true;
        if (!self.utilization) c.gpu_mem_util = 0.98;
        if (!self.slots) c.max_active_seqs = if (is_dspine2) 1 else 4;
        if (!is_dspine2) {
            c.speculator_mode = .dspark;
            if (!c.mtp_steps_explicit) c.mtp_steps = .k5;
        }
    }
};

/// Apply execution options before parsing explicit fields.
/// This leaves temperature, seed, thinking, tools and output length alone.
pub fn requestDefaults(mode: Mode, s: anytype) void {
    if (mode == .off) return;
    s.hix2_draft_depth = 5;
    s.hix2_fitq2_draft_three = true;
    s.hix2_fitq2_expert48 = true;
    s.hix2_fitq2_adaptive_loan = true;
    s.hix2_fitq2_host_reduce = true;
    s.hix2_fitq2_stage_min_uses = 1;
    s.hix2_fitq2_tile_verify = true;
    s.hix2_fitq2_compact_groups = true;
    s.hix2_fitq2_plain8 = true;
    s.hix2_fitq2_gate_first = true;
    s.hix2_fitq2_reuse8 = false;
    s.hix2_fitq2_grid24 = true;
    s.hix2_fitq2_pair_issue = true;
    s.hix2_fitq2_wide_prefill = true;
    s.hix2_fitq2_align_tail = true;
    s.hix2_fitq2_tail_cone = false;
    s.hix2_fitq2_taper = false;
    s.hix2_fitq2_frequency = false;
    s.hix2_fitq2_copy_blocks = 4;
    switch (mode) {
        .off => unreachable,
        .c1 => {
            // Enable joint 2..4-slot DSpark verification when >=2 decode slots are active,
            // while keeping active_dec == 1 on the narrow_index path.
            s.hix2_fitq2_draft_batch = true;
            s.hix2_fitq2_joint_mla = true;
            s.hix2_fitq2_row_select = false;
            s.hix2_fitq2_shared_tail = true;
            s.hix2_fitq2_head24 = true;
            s.hix2_fitq2_score_floor = 40;
            s.hix2_fitq2_limit_gate = true;
            s.hix2_fitq2_group_index = true;
            s.hix2_fitq2_joint24 = true;
            s.hix2_fitq2_vary_depth = true;
            s.hix2_fitq2_joint_shardq = true;
            s.hix2_fitq2_joint16 = true;
            s.hix2_fitq2_joint = true;
            s.hix2_fitq2_mixed_budget = false;
            s.hix2_fitq2_mixed_floor = false;
            s.hix2_fitq2_yield_tail = false;
            s.hix2_fitq2_preserve_hot = false;
            s.hix2_fitq2_round_hint = true;
            s.hix2_fitq2_check_index = false;
            s.hix2_fitq2_byte_cache = false;
            s.hix2_fitq2_sixth = false;
            s.hix2_fitq2_resident_first = false;
            s.hix2_fitq2_narrow_index = true;
            s.hix2_fitq2_gate_norm = false;
            s.hix2_fitq2_pf_fences = false;
        },
        .c2, .c4 => {
            s.hix2_fitq2_draft_batch = true;
            s.hix2_fitq2_joint_mla = true;
            s.hix2_fitq2_row_select = false;
            s.hix2_fitq2_shared_tail = true;
            s.hix2_fitq2_head24 = true;
            s.hix2_fitq2_score_floor = 40;
            s.hix2_fitq2_limit_gate = true;
            s.hix2_fitq2_group_index = true;
            s.hix2_fitq2_joint24 = true;
            s.hix2_fitq2_vary_depth = true;
            s.hix2_fitq2_joint_shardq = true;
            s.hix2_fitq2_joint16 = true;
            s.hix2_fitq2_joint = true;
            s.hix2_fitq2_mixed_budget = false;
            s.hix2_fitq2_mixed_floor = false;
            s.hix2_fitq2_yield_tail = false;
            s.hix2_fitq2_preserve_hot = false;
            s.hix2_fitq2_round_hint = true;
            s.hix2_fitq2_rope_batch = mode == .c2;
            s.hix2_fitq2_align_group = mode == .c2;
            s.hix2_fitq2_drain = mode == .c2;
        },
    }
}

test "fitq2_preset symmetric_pcie overrides ASYM_PAIRS and c1 enables joint verify with narrow_index" {
    const prev = symmetric_pcie;
    defer symmetric_pcie = prev;
    symmetric_pcie = false;
    try std.testing.expectEqualStrings("1", fallback(.c1, "HIX2_DS41_FITQ2_ASYM_PAIRS").?);
    try std.testing.expectEqualStrings("1", fallback(.c1, "HIX2_DS41_FITQ2_DECODE_MAILBOX").?);
    symmetric_pcie = true;
    try std.testing.expectEqualStrings("0", fallback(.c1, "HIX2_DS41_FITQ2_ASYM_PAIRS").?);
    try std.testing.expectEqualStrings("0", fallback(.c1, "HIX2_DS41_FITQ2_DECODE_MAILBOX").?);
    try std.testing.expect(fallback(.off, "HIX2_DS41_FITQ2_ASYM_PAIRS") == null);
    try std.testing.expect(fallback(.off, "HIX2_DS41_FITQ2_DECODE_MAILBOX") == null);
    var opts: struct {
        hix2_draft_depth: u32 = 0,
        hix2_fitq2_draft_three: bool = false,
        hix2_fitq2_expert48: bool = false,
        hix2_fitq2_adaptive_loan: bool = false,
        hix2_fitq2_host_reduce: bool = false,
        hix2_fitq2_stage_min_uses: u32 = 0,
        hix2_fitq2_tile_verify: bool = false,
        hix2_fitq2_compact_groups: bool = false,
        hix2_fitq2_plain8: bool = false,
        hix2_fitq2_gate_first: bool = false,
        hix2_fitq2_reuse8: bool = true,
        hix2_fitq2_grid24: bool = false,
        hix2_fitq2_pair_issue: bool = false,
        hix2_fitq2_wide_prefill: bool = false,
        hix2_fitq2_align_tail: bool = false,
        hix2_fitq2_tail_cone: bool = true,
        hix2_fitq2_taper: bool = true,
        hix2_fitq2_frequency: bool = true,
        hix2_fitq2_copy_blocks: u32 = 0,
        hix2_fitq2_draft_batch: bool = false,
        hix2_fitq2_joint_mla: bool = false,
        hix2_fitq2_row_select: bool = true,
        hix2_fitq2_shared_tail: bool = false,
        hix2_fitq2_head24: bool = false,
        hix2_fitq2_score_floor: u32 = 0,
        hix2_fitq2_group_index: bool = false,
        hix2_fitq2_joint24: bool = false,
        hix2_fitq2_vary_depth: bool = false,
        hix2_fitq2_joint_shardq: bool = false,
        hix2_fitq2_joint16: bool = false,
        hix2_fitq2_joint: bool = false,
        hix2_fitq2_mixed_budget: bool = true,
        hix2_fitq2_mixed_floor: bool = true,
        hix2_fitq2_yield_tail: bool = true,
        hix2_fitq2_preserve_hot: bool = true,
        hix2_fitq2_round_hint: bool = false,
        hix2_fitq2_check_index: bool = true,
        hix2_fitq2_byte_cache: bool = true,
        hix2_fitq2_sixth: bool = true,
        hix2_fitq2_resident_first: bool = true,
        hix2_fitq2_narrow_index: bool = false,
        hix2_fitq2_gate_norm: bool = true,
        hix2_fitq2_limit_gate: bool = false,
        hix2_fitq2_pf_fences: bool = true,
        hix2_fitq2_rope_batch: bool = false,
        hix2_fitq2_align_group: bool = false,
        hix2_fitq2_drain: bool = false,
    } = .{};
    requestDefaults(.c1, &opts);
    try std.testing.expect(opts.hix2_fitq2_joint and opts.hix2_fitq2_joint24 and opts.hix2_fitq2_narrow_index);
    try std.testing.expectEqual(@as(u32, 40), opts.hix2_fitq2_score_floor);
    try std.testing.expect(opts.hix2_fitq2_limit_gate);
    try std.testing.expect(!opts.hix2_fitq2_rope_batch and !opts.hix2_fitq2_drain);
}
