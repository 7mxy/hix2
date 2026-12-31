//! Process-local defaults for an explicitly requested Linux V620 serve preset.
const std = @import("std");

pub const name = "ds41-fitq2-v620-tp4";
pub const Mode = enum { off, c1, c2, c4 };
// Set once in main, before workers start. CLI parsing alone has no global side effects.
pub var active: Mode = .off;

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
});

pub fn fallback(mode: Mode, key: [*:0]const u8) ?[]const u8 {
    if (mode == .off) return null;
    return defaults.get(std.mem.span(key));
}

pub fn nativeD7() bool {
    return @import("env.zig").getSlice("HIX2_DS41_FITQ2_D7_DIR") != null;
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

    pub fn apply(self: Overrides, c: anytype, out: anytype, native_d7: bool) !void {
        if (c.fitq2_preset == .off) return;
        if (c.backend_kind != .kfd_aql or c.pp_world != 1 or (c.tp_world_opt orelse 4) != 4) {
            try out.print("The V620 TP4 preset requires KFD, --tp 4 and --pp 1.\n", .{});
            return error.InvalidArgs;
        }
        if (native_d7) {
            if (c.fitq2_preset != .c1 or c.speculator_mode != .auto or c.mtp_model_spec != null or c.mtp_steps_explicit) {
                try out.print("Native D7 requires the C1 preset. Omit --mtp-model and --mtp-steps.\n", .{});
                return error.InvalidArgs;
            }
            // The target-only span planner does not budget for the D7 arenas.
            // At chunk 4096, span 8 would reserve an extra 2568 MiB per rank.
            if (c.prefill_span_opt == null) c.prefill_span_opt = 1;
        } else if ((c.speculator_mode != .auto and c.speculator_mode != .dspark) or c.mtp_model_spec == null) {
            try out.print("The V620 TP4 preset requires --mtp-model with a DSpark companion.\n", .{});
            return error.InvalidArgs;
        }
        c.tp_world_opt = 4;
        if (c.gpus_csv == null) c.gpus_csv = "0,1,2,3";
        if (c.max_seq_len_opt == null) c.max_seq_len_opt = 262144;
        if (c.moe_offload_pct == null) c.moe_offload_pct = 79;
        if (c.prefill_chunk_opt == null) c.prefill_chunk_opt = 4096;
        if (c.host_embed_opt == null) c.host_embed_opt = true;
        if (!self.sdma) c.sdma_enabled = true;
        if (!self.utilization) c.gpu_mem_util = 0.98;
        if (!self.slots) c.max_active_seqs = 4;
        c.speculator_mode = if (native_d7) .none else .dspark;
        if (!c.mtp_steps_explicit) c.mtp_steps = .k5;
    }
};

/// Apply execution options before parsing explicit fields.
/// This leaves temperature, seed, thinking, tools and output length alone.
pub fn requestDefaults(mode: Mode, s: anytype) void {
    if (mode == .off) return;
    s.hix2_draft_depth = 5;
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
            s.hix2_fitq2_joint_shardq = false;
            s.hix2_fitq2_check_index = false;
            s.hix2_fitq2_byte_cache = false;
            s.hix2_fitq2_sixth = false;
            s.hix2_fitq2_resident_first = false;
            s.hix2_fitq2_narrow_index = true;
            s.hix2_fitq2_gate_norm = false;
            s.hix2_fitq2_limit_gate = false;
            s.hix2_fitq2_pf_fences = false;
        },
        .c2, .c4 => {
            s.hix2_fitq2_draft_batch = true;
            s.hix2_fitq2_joint_mla = true;
            s.hix2_fitq2_row_select = false;
            s.hix2_fitq2_shared_tail = true;
            s.hix2_fitq2_head24 = true;
            s.hix2_fitq2_score_floor = 25;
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
