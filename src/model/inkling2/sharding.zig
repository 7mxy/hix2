const std = @import("std");
const abi = @import("abi");
const hi2 = @import("../../loader/hi2_repack.zig");
const pp_plan = @import("../../sched/pp_plan.zig");
const tp_policy = @import("../../sched/tp_policy.zig");
const cfg = @import("config.zig").Inkling2Config;
const kv_conv_pager = @import("kv_conv_pager.zig");

/// Maximum TP world size supported by both `tp_policy` and the Inkling-2 P2P ABI.
pub const MAX_TP_WORLD: usize = @min(tp_policy.MAX_TP_WORLD, @as(usize, abi.HIX2_TP_MAX_WORLD));

/// Tensor-parallel sharding plan for Inkling-2 across any `tp_world` in `1..MAX_TP_WORLD`
/// (including non-power-of-2 worlds such as `TP=3` or `TP=6` when head/intermediate
/// divisibility permits).
///
/// Reuses `src/sched/tp_policy.zig` for head, GQA KV-head, intermediate, and vocab sharding,
/// plus `hi2.computeTpSliceParams` for K-first HI2 v4 `down_proj` (`w2`) tile alignment.
pub const Inkling2ShardingPlan = struct {
    tp_world: u32,
    tp_rank: u32,
    num_heads_glob: u32,
    num_kv_heads_glob: u32,
    inter_glob: u32,
    vocab_size: u32,
    q_heads: tp_policy.TpShardPlan,
    kv_heads: tp_policy.KvHeadShard,
    inter: tp_policy.TpShardPlan,
    inter_tp: hi2.TpSliceParams,
    vocab: tp_policy.TpShardPlan,

    pub fn init(
        nh_glob: u32,
        nkv_glob: u32,
        inter_glob: u32,
        vocab_size: u32,
        tp_world: u32,
        tp_rank: u32,
    ) !Inkling2ShardingPlan {
        try tp_policy.validateTpWorld(tp_world);
        if (tp_world > MAX_TP_WORLD) return error.InvalidTpWorld;
        if (tp_rank >= tp_world) return error.InvalidTpRank;

        const q_heads = try tp_policy.computeHeadShard(nh_glob, tp_world, tp_rank);
        const kv_heads = try tp_policy.computeKvHeadShard(nkv_glob, tp_world, tp_rank);
        const inter = try tp_policy.computeExactShard(inter_glob, tp_world, tp_rank, 1);
        const inter_tp = try hi2.computeTpSliceParams(inter_glob, tp_world, tp_rank);
        const vocab = try tp_policy.computeBalancedShard(vocab_size, tp_world, tp_rank, 1, 0);

        return .{
            .tp_world = tp_world,
            .tp_rank = tp_rank,
            .num_heads_glob = nh_glob,
            .num_kv_heads_glob = nkv_glob,
            .inter_glob = inter_glob,
            .vocab_size = vocab_size,
            .q_heads = q_heads,
            .kv_heads = kv_heads,
            .inter = inter,
            .inter_tp = inter_tp,
            .vocab = vocab,
        };
    }

    pub fn initDefault(vocab_size: u32, tp_world: u32, tp_rank: u32) !Inkling2ShardingPlan {
        return init(
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
            cfg.intermediate_size,
            vocab_size,
            tp_world,
            tp_rank,
        );
    }

    /// Validates whether this sharding plan matches the current Inkling-2 GPU kernel ABI.
    ///
    /// Current Inkling-2 kernels (`inkling2_megakernel.hip`, `inkling2_prefill_attn.hip`,
    /// `inkling2_dspark.hip`) and weight slicers require disjoint per-rank KV-head shards
    /// (`num_kv_heads_glob % tp_world == 0`) so that each rank preserves the global GQA
    /// ratio `num_heads_glob / num_kv_heads_glob` (`3:1` for Inkling-2-Mini) and slices
    /// KV/conv/dyn tensors at `tp_rank * nkv_local`.
    ///
    /// For default Inkling-2-Mini (`nh=24, nkv=8, inter=1152`), this permits `TP=1, 2, 4, 8`
    /// while `TP=3`/`TP=6` remain valid in `init()` with replicated KV heads (`kv_heads.sharded == false`)
    /// until the attention kernels gain cross-group KV indexing.
    pub fn supportsCurrentKernelAbi(self: Inkling2ShardingPlan) bool {
        if (self.tp_world == 1) return true;
        if (!self.kv_heads.sharded) return false;
        if ((self.num_kv_heads_glob % self.tp_world) != 0) return false;
        if (self.kv_heads.local_heads == 0) return false;
        if ((self.q_heads.len % self.kv_heads.local_heads) != 0) return false;
        if ((self.num_heads_glob % self.num_kv_heads_glob) != 0) return false;
        return (self.q_heads.len / self.kv_heads.local_heads) ==
            (self.num_heads_glob / self.num_kv_heads_glob);
    }

    pub fn initForKernelAbi(
        nh_glob: u32,
        nkv_glob: u32,
        inter_glob: u32,
        vocab_size: u32,
        tp_world: u32,
        tp_rank: u32,
    ) !Inkling2ShardingPlan {
        const plan = try init(nh_glob, nkv_glob, inter_glob, vocab_size, tp_world, tp_rank);
        if (!plan.supportsCurrentKernelAbi()) {
            return error.InvalidTpGeometry;
        }
        return plan;
    }

    pub fn numHeadsLocal(self: Inkling2ShardingPlan) u32 {
        return self.q_heads.len;
    }

    pub fn numKvHeadsLocal(self: Inkling2ShardingPlan) u32 {
        return self.kv_heads.local_heads;
    }

    pub fn interLocal(self: Inkling2ShardingPlan) u32 {
        return self.inter.len;
    }

    pub fn vocabStart(self: Inkling2ShardingPlan) u32 {
        return self.vocab.off;
    }

    pub fn vocabLocal(self: Inkling2ShardingPlan) u32 {
        return self.vocab.len;
    }
};

/// Partitioning mode for Inkling-2 pipeline parallelism (`PP=N`).
///
/// Inkling-2 executes 24 physical layers across 48 visits (`[0..6)` pre-loop,
/// `[6..18)` × 3 passes, `[18..24)` post-loop):
/// - `visit_unidirectional`: partitions `[0, total_visits)` contiguously so each stage
///   runs once per token (`pp_world - 1` inter-stage transfers per token). Loop-core
///   physical layers shared by neighboring visit ranges must be resident on both stages.
/// - `physical_layers`: partitions `[0, num_hidden_layers)` contiguously with zero
///   duplicated weights, at the cost of extra inter-stage hops on loop wrap-around.
pub const PpPartitionMode = enum {
    visit_unidirectional,
    physical_layers,
};

pub const Inkling2StagePlan = struct {
    mode: PpPartitionMode,
    inner: pp_plan.StagePlan,

    pub fn plan(
        mode: PpPartitionMode,
        tp_world: u32,
        pp_world: u32,
        num_gpus: usize,
        profile: pp_plan.LayerCostProfile,
        explicit_splits_csv: ?[]const u8,
    ) pp_plan.PlanError!Inkling2StagePlan {
        const total: u32 = switch (mode) {
            .visit_unidirectional => cfg.total_visits,
            .physical_layers => cfg.num_hidden_layers,
        };
        return .{
            .mode = mode,
            .inner = try pp_plan.planStages(total, tp_world, pp_world, num_gpus, profile, explicit_splits_csv),
        };
    }

    pub fn planVisits(
        tp_world: u32,
        pp_world: u32,
        num_gpus: usize,
        profile: pp_plan.LayerCostProfile,
        explicit_splits_csv: ?[]const u8,
    ) pp_plan.PlanError!Inkling2StagePlan {
        return plan(.visit_unidirectional, tp_world, pp_world, num_gpus, profile, explicit_splits_csv);
    }

    pub fn planPhysicalLayers(
        tp_world: u32,
        pp_world: u32,
        num_gpus: usize,
        profile: pp_plan.LayerCostProfile,
        explicit_splits_csv: ?[]const u8,
    ) pp_plan.PlanError!Inkling2StagePlan {
        return plan(.physical_layers, tp_world, pp_world, num_gpus, profile, explicit_splits_csv);
    }

    pub fn slice(self: *const Inkling2StagePlan) []const pp_plan.StageSlice {
        return self.inner.slice();
    }

    pub fn stageSlice(self: *const Inkling2StagePlan, stage_idx: u32) pp_plan.PlanError!pp_plan.StageSlice {
        if (stage_idx >= self.inner.pp_world) return error.InvalidStageIndex;
        return self.inner.stages[stage_idx];
    }

    pub fn stageGpus(self: *const Inkling2StagePlan, all_gpus: []const u32, stage_idx: u32) pp_plan.PlanError![]const u32 {
        return self.inner.stageGpus(all_gpus, stage_idx);
    }

    pub fn stageUsesPhysicalLayer(self: *const Inkling2StagePlan, stage_idx: u32, layer_idx: u32) pp_plan.PlanError!bool {
        const st = try self.stageSlice(stage_idx);
        if (layer_idx >= cfg.num_hidden_layers) return false;
        return switch (self.mode) {
            .physical_layers => st.containsLayer(layer_idx),
            .visit_unidirectional => {
                for (st.layer_start..st.layer_end) |vi| {
                    if (kv_conv_pager.VISIT_TABLE[vi].layer_idx == layer_idx) return true;
                }
                return false;
            },
        };
    }

    pub fn stagePhysicalLayerCount(self: *const Inkling2StagePlan, stage_idx: u32) pp_plan.PlanError!u32 {
        const st = try self.stageSlice(stage_idx);
        return switch (self.mode) {
            .physical_layers => st.layerCount(),
            .visit_unidirectional => {
                var used: [cfg.num_hidden_layers]bool = @splat(false);
                var count: u32 = 0;
                for (st.layer_start..st.layer_end) |vi| {
                    const li = kv_conv_pager.VISIT_TABLE[vi].layer_idx;
                    if (!used[li]) {
                        used[li] = true;
                        count += 1;
                    }
                }
                return count;
            },
        };
    }

    /// Returns the stage index owning a given execution visit `v` in `[0, total_visits)`.
    pub fn ownerStageForVisit(self: *const Inkling2StagePlan, visit_idx: u32) pp_plan.PlanError!u32 {
        if (visit_idx >= kv_conv_pager.NUM_VISITS) return error.InvalidLayerRange;
        const target_idx: u32 = switch (self.mode) {
            .visit_unidirectional => visit_idx,
            .physical_layers => kv_conv_pager.VISIT_TABLE[visit_idx].layer_idx,
        };
        for (self.inner.slice()) |st| {
            if (st.containsLayer(target_idx)) return st.stage_idx;
        }
        return error.InvalidLayerRange;
    }

    /// Counts inter-stage activation transfers required per decoded token across the
    /// full 48-visit Inkling-2 schedule.
    pub fn stageCrossingsPerToken(self: *const Inkling2StagePlan) u32 {
        var crossings: u32 = 0;
        var prev_stage = self.ownerStageForVisit(0) catch return 0;
        for (1..kv_conv_pager.NUM_VISITS) |vi| {
            const cur_stage = self.ownerStageForVisit(@intCast(vi)) catch return crossings;
            if (cur_stage != prev_stage) {
                crossings += 1;
                prev_stage = cur_stage;
            }
        }
        return crossings;
    }

    /// Returns whether a `.hix2pack` tensor entry belongs on `stage_idx`.
    pub fn entryBelongsToStage(self: *const Inkling2StagePlan, stage_idx: u32, name: []const u8) pp_plan.PlanError!bool {
        const st = try self.stageSlice(stage_idx);
        if (std.mem.eql(u8, name, "embed_tokens.weight") or std.mem.eql(u8, name, "embed_norm.weight")) {
            return st.has_embed;
        }
        if (std.mem.eql(u8, name, "norm.weight") or
            std.mem.eql(u8, name, "final_ar_q") or
            std.mem.eql(u8, name, "lm_head.weight"))
        {
            return st.has_head;
        }
        if (std.mem.startsWith(u8, name, "vis.")) return st.has_embed;
        if (std.mem.startsWith(u8, name, "mtp.")) return st.has_head;
        if (std.mem.eql(u8, name, "msg_queries")) {
            for (cfg.loop_start..cfg.loop_end) |l| {
                if (try self.stageUsesPhysicalLayer(stage_idx, @intCast(l))) return true;
            }
            return false;
        }
        if (name.len > 2 and name[0] == 'L' and name[1] >= '0' and name[1] <= '9') {
            var idx_end: usize = 1;
            while (idx_end < name.len and name[idx_end] >= '0' and name[idx_end] <= '9') : (idx_end += 1) {}
            if (idx_end < name.len and name[idx_end] == '.') {
                const l_idx = std.fmt.parseInt(u32, name[1..idx_end], 10) catch return true;
                return self.stageUsesPhysicalLayer(stage_idx, l_idx);
            }
        }
        return true;
    }
};

// ---------------------------------------------------------------------------
// Host unit tests
// ---------------------------------------------------------------------------

test "Inkling2ShardingPlan TP=1/2/3/4/6/8 head, inter, and vocab sharding invariants" {
    const t = std.testing;
    const vocab_cases = [_]u32{ 4096, cfg.vocab_size, cfg.padded_vocab_size };
    const worlds = [_]u32{ 1, 2, 3, 4, 6, 8 };

    for (vocab_cases) |V| {
        for (worlds) |W| {
            var q_cursor: u32 = 0;
            var i_cursor: u32 = 0;
            var v_cursor: u32 = 0;
            var kv_sum: u32 = 0;

            for (0..W) |ri| {
                const r: u32 = @intCast(ri);
                const p = try Inkling2ShardingPlan.initDefault(V, W, r);

                try t.expectEqual(W, p.tp_world);
                try t.expectEqual(r, p.tp_rank);

                // Q heads: disjoint contiguous exact split of 24 heads.
                try t.expectEqual(q_cursor, p.q_heads.off);
                try t.expectEqual(cfg.num_attention_heads / W, p.q_heads.len);
                q_cursor += p.q_heads.len;

                // Intermediate: disjoint contiguous exact split of 1152 and matches hi2 slice params.
                try t.expectEqual(i_cursor, p.inter.off);
                try t.expectEqual(cfg.intermediate_size / W, p.inter.len);
                try t.expectEqual(p.inter.off, p.inter_tp.lo);
                try t.expectEqual(p.inter.len, p.inter_tp.k_local);
                i_cursor += p.inter.len;

                // Vocab: disjoint contiguous balanced split (max imbalance <= 1 row).
                try t.expectEqual(v_cursor, p.vocab.off);
                try t.expect(p.vocab.len >= V / W);
                try t.expect(p.vocab.len <= (V + W - 1) / W);
                v_cursor += p.vocab.len;

                // KV heads: sharded for 1/2/4/8, replicated for 3/6 on nkv=8.
                if (cfg.num_key_value_heads % W == 0) {
                    try t.expect(W == 1 or p.kv_heads.sharded);
                    try t.expectEqual(cfg.num_key_value_heads / W, p.kv_heads.local_heads);
                    try t.expect(p.supportsCurrentKernelAbi());
                    kv_sum += p.kv_heads.local_heads;
                } else {
                    try t.expect(!p.kv_heads.sharded);
                    try t.expectEqual(cfg.num_key_value_heads, p.kv_heads.local_heads);
                    try t.expect(!p.supportsCurrentKernelAbi());
                    try t.expectError(error.InvalidTpGeometry, Inkling2ShardingPlan.initForKernelAbi(
                        cfg.num_attention_heads,
                        cfg.num_key_value_heads,
                        cfg.intermediate_size,
                        V,
                        W,
                        r,
                    ));
                }
            }

            try t.expectEqual(cfg.num_attention_heads, q_cursor);
            try t.expectEqual(cfg.intermediate_size, i_cursor);
            try t.expectEqual(V, v_cursor);
            if (cfg.num_key_value_heads % W == 0) {
                try t.expectEqual(cfg.num_key_value_heads, kv_sum);
            }
        }
    }

    // Verify TP=3 exact HI2 tile alignment on Inkling-2 inter=1152 (384 = 3 * 128).
    for (0..3) |ri| {
        const p3 = try Inkling2ShardingPlan.initDefault(cfg.vocab_size, 3, @intCast(ri));
        try t.expectEqual(@as(u32, 8), p3.numHeadsLocal());
        try t.expectEqual(@as(u32, 384), p3.interLocal());
        try t.expectEqual(@as(u32, 0), p3.inter_tp.act_offset);
        try t.expectEqual(@as(u32, 384), p3.inter_tp.k_pad);
        try t.expectEqual(@as(u32, 66_686), p3.vocabLocal());
        try t.expectEqual(@as(u32, @intCast(ri * 66_686)), p3.vocabStart());
    }

    // Verify TP=3 kernel ABI succeeds on a TP=3-divisible GQA config (nh=24, nkv=6, inter=1152).
    const p3_gqa = try Inkling2ShardingPlan.initForKernelAbi(24, 6, 1152, cfg.vocab_size, 3, 1);
    try t.expectEqual(@as(u32, 8), p3_gqa.numHeadsLocal());
    try t.expectEqual(@as(u32, 2), p3_gqa.numKvHeadsLocal());
    try t.expect(p3_gqa.kv_heads.sharded);
    try t.expect(p3_gqa.supportsCurrentKernelAbi());
}

test "Inkling2ShardingPlan rejects invalid worlds, ranks, and divisibility" {
    const t = std.testing;

    // Invalid worlds & ranks.
    try t.expectError(error.InvalidTpWorld, Inkling2ShardingPlan.initDefault(cfg.vocab_size, 0, 0));
    try t.expectError(error.InvalidTpWorld, Inkling2ShardingPlan.initDefault(cfg.vocab_size, @intCast(MAX_TP_WORLD + 1), 0));
    try t.expectError(error.InvalidTpRank, Inkling2ShardingPlan.initDefault(cfg.vocab_size, 4, 4));
    try t.expectError(error.InvalidTpRank, Inkling2ShardingPlan.initDefault(cfg.vocab_size, 3, 5));

    // Indivisible Q heads (24 % 5 != 0, 24 % 7 != 0).
    try t.expectError(error.UnsupportedTpSharding, Inkling2ShardingPlan.initDefault(cfg.vocab_size, 5, 0));
    try t.expectError(error.UnsupportedTpSharding, Inkling2ShardingPlan.initDefault(cfg.vocab_size, 7, 0));

    // Indivisible intermediate size (1000 % 3 != 0) even when Q heads (24) and KV heads (6) divide by 3.
    try t.expectError(error.UnsupportedTpSharding, Inkling2ShardingPlan.init(24, 6, 1000, cfg.vocab_size, 3, 0));

    // Vocab smaller than tp_world cannot leave non-empty shards on all ranks.
    try t.expectError(error.UnsupportedTpSharding, Inkling2ShardingPlan.init(24, 6, 1152, 2, 3, 0));

    // Kernel ABI rejects mismatched rank/GQA ratio (e.g. nkv=4, tp_world=8 -> 1 KV head per 2 ranks).
    try t.expectError(error.InvalidTpGeometry, Inkling2ShardingPlan.initForKernelAbi(24, 4, 1152, cfg.vocab_size, 8, 0));

    // Kernel ABI also surfaces error.InvalidTpGeometry on invalid default TP=5.
    try t.expectError(error.UnsupportedTpSharding, Inkling2ShardingPlan.initForKernelAbi(
        cfg.num_attention_heads,
        cfg.num_key_value_heads,
        cfg.intermediate_size,
        cfg.vocab_size,
        5,
        0,
    ));
}

test "Inkling2StagePlan PP=2/3 layer-range and unidirectional visit partitioning" {
    const t = std.testing;

    // 1. Physical-layer partitioning: 24 layers across PP=2 (12/12) and PP=3 (8/8/8).
    const phys_pp2 = try Inkling2StagePlan.planPhysicalLayers(1, 2, 2, .{}, null);
    try t.expectEqual(@as(u32, 12), (try phys_pp2.stageSlice(0)).layerCount());
    try t.expectEqual(@as(u32, 12), (try phys_pp2.stageSlice(1)).layerCount());
    try t.expectEqual(@as(u32, 0), (try phys_pp2.stageSlice(0)).layer_start);
    try t.expectEqual(@as(u32, 12), (try phys_pp2.stageSlice(0)).layer_end);
    try t.expectEqual(@as(u32, 12), (try phys_pp2.stageSlice(1)).layer_start);
    try t.expectEqual(@as(u32, 24), (try phys_pp2.stageSlice(1)).layer_end);
    try t.expect(try phys_pp2.entryBelongsToStage(0, "embed_tokens.weight"));
    try t.expect(!try phys_pp2.entryBelongsToStage(1, "embed_tokens.weight"));
    try t.expect(!try phys_pp2.entryBelongsToStage(0, "lm_head.weight"));
    try t.expect(try phys_pp2.entryBelongsToStage(1, "lm_head.weight"));
    try t.expect(try phys_pp2.entryBelongsToStage(0, "L11.w_q"));
    try t.expect(!try phys_pp2.entryBelongsToStage(1, "L11.w_q"));
    try t.expect(!try phys_pp2.entryBelongsToStage(0, "L12.w_q"));
    try t.expect(try phys_pp2.entryBelongsToStage(1, "L12.w_q"));
    try t.expect(try phys_pp2.entryBelongsToStage(0, "msg_queries"));
    try t.expect(try phys_pp2.entryBelongsToStage(1, "msg_queries"));
    // Looped core [6..18) crosses the 11|12 boundary 5 times per token.
    try t.expectEqual(@as(u32, 5), phys_pp2.stageCrossingsPerToken());

    const phys_pp3 = try Inkling2StagePlan.planPhysicalLayers(2, 3, 6, .{}, null);
    try t.expectEqual(@as(u32, 8), (try phys_pp3.stageSlice(0)).layerCount());
    try t.expectEqual(@as(u32, 8), (try phys_pp3.stageSlice(1)).layerCount());
    try t.expectEqual(@as(u32, 8), (try phys_pp3.stageSlice(2)).layerCount());
    try t.expectEqual(@as(u32, 0), (try phys_pp3.stageSlice(0)).layer_start);
    try t.expectEqual(@as(u32, 8), (try phys_pp3.stageSlice(0)).layer_end);
    try t.expectEqual(@as(u32, 8), (try phys_pp3.stageSlice(1)).layer_start);
    try t.expectEqual(@as(u32, 16), (try phys_pp3.stageSlice(1)).layer_end);
    try t.expectEqual(@as(u32, 16), (try phys_pp3.stageSlice(2)).layer_start);
    try t.expectEqual(@as(u32, 24), (try phys_pp3.stageSlice(2)).layer_end);
    // Only stage 1 holds loop layers 8..15, wait: stages 0 (6..7), 1 (8..15), 2 (16..17) all touch loop core!
    try t.expect(try phys_pp3.entryBelongsToStage(0, "msg_queries"));
    try t.expect(try phys_pp3.entryBelongsToStage(1, "msg_queries"));
    try t.expect(try phys_pp3.entryBelongsToStage(2, "msg_queries"));
    // Hybrid TP=2 x PP=3 GPU slicing.
    const gpus6 = [_]u32{ 1, 2, 3, 4, 6, 7 };
    try t.expectEqualSlices(u32, &.{ 1, 2 }, try phys_pp3.stageGpus(&gpus6, 0));
    try t.expectEqualSlices(u32, &.{ 3, 4 }, try phys_pp3.stageGpus(&gpus6, 1));
    try t.expectEqualSlices(u32, &.{ 6, 7 }, try phys_pp3.stageGpus(&gpus6, 2));

    // 2. Unidirectional visit partitioning: 48 visits across PP=2 (24/24) and PP=3 (16/16/16).
    const vis_pp2 = try Inkling2StagePlan.planVisits(1, 2, 2, .{}, null);
    try t.expectEqual(@as(u32, 24), (try vis_pp2.stageSlice(0)).layerCount());
    try t.expectEqual(@as(u32, 24), (try vis_pp2.stageSlice(1)).layerCount());
    try t.expectEqual(@as(u32, 1), vis_pp2.stageCrossingsPerToken());
    // Visits 0..23 touch physical layers 0..17 (18 layers); visits 24..47 touch physical layers 6..23 (18 layers).
    try t.expectEqual(@as(u32, 18), try vis_pp2.stagePhysicalLayerCount(0));
    try t.expectEqual(@as(u32, 18), try vis_pp2.stagePhysicalLayerCount(1));
    try t.expect(try vis_pp2.stageUsesPhysicalLayer(0, 17));
    try t.expect(!try vis_pp2.stageUsesPhysicalLayer(0, 18));
    try t.expect(!try vis_pp2.stageUsesPhysicalLayer(1, 5));
    try t.expect(try vis_pp2.stageUsesPhysicalLayer(1, 6));

    const vis_pp3 = try Inkling2StagePlan.planVisits(1, 3, 3, .{}, null);
    try t.expectEqual(@as(u32, 16), (try vis_pp3.stageSlice(0)).layerCount());
    try t.expectEqual(@as(u32, 16), (try vis_pp3.stageSlice(1)).layerCount());
    try t.expectEqual(@as(u32, 16), (try vis_pp3.stageSlice(2)).layerCount());
    try t.expectEqual(@as(u32, 2), vis_pp3.stageCrossingsPerToken());
    // Verify visit coverage is contiguous and complete across 0..48.
    for (0..kv_conv_pager.NUM_VISITS) |vi| {
        const owner = try vis_pp3.ownerStageForVisit(@intCast(vi));
        try t.expectEqual(@as(u32, @intCast(vi / 16)), owner);
    }

    // 3. Explicit splits and invalid topology rejections.
    const exp_pp3 = try Inkling2StagePlan.planPhysicalLayers(1, 3, 3, .{}, "6,12,6");
    try t.expectEqual(@as(u32, 6), (try exp_pp3.stageSlice(0)).layerCount());
    try t.expectEqual(@as(u32, 12), (try exp_pp3.stageSlice(1)).layerCount());
    try t.expectEqual(@as(u32, 6), (try exp_pp3.stageSlice(2)).layerCount());
    try t.expect(!try exp_pp3.entryBelongsToStage(0, "msg_queries"));
    try t.expect(try exp_pp3.entryBelongsToStage(1, "msg_queries"));
    try t.expect(!try exp_pp3.entryBelongsToStage(2, "msg_queries"));

    try t.expectError(error.TopologyMismatch, Inkling2StagePlan.planPhysicalLayers(2, 3, 4, .{}, null));
    try t.expectError(error.SplitSumMismatch, Inkling2StagePlan.planPhysicalLayers(1, 3, 3, .{}, "8,8,7"));
    try t.expectError(error.InvalidStageIndex, phys_pp2.stageSlice(2));
}
