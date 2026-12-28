const std = @import("std");

pub const MAX_PP_WORLD: usize = 16;
pub const MAX_AUTO_LAYERS: usize = 256;

/// Contiguous transformer layer slice assigned to a single pipeline stage.
/// `layer_end` is exclusive (`layer_start < layer_end <= total_layers`).
pub const StageSlice = struct {
    stage_idx: u32,
    pp_world: u32 = 1,
    layer_start: u32,
    layer_end: u32,
    has_embed: bool,
    has_head: bool,

    pub fn layerCount(self: StageSlice) u32 {
        return self.layer_end -| self.layer_start;
    }

    pub fn containsLayer(self: StageSlice, layer_idx: u32) bool {
        return layer_idx >= self.layer_start and layer_idx < self.layer_end;
    }

    pub fn localLayerIdx(self: StageSlice, global_layer_idx: u32) ?u32 {
        if (!self.containsLayer(global_layer_idx)) return null;
        return global_layer_idx - self.layer_start;
    }

    pub fn isFullModel(self: StageSlice, total_layers: u32) bool {
        return self.stage_idx == 0 and
            self.pp_world == 1 and
            self.layer_start == 0 and
            self.layer_end == total_layers and
            self.has_embed and
            self.has_head;
    }

    pub fn fullModel(total_layers: u32) StageSlice {
        return .{
            .stage_idx = 0,
            .pp_world = 1,
            .layer_start = 0,
            .layer_end = total_layers,
            .has_embed = true,
            .has_head = true,
        };
    }

    pub fn validate(self: StageSlice, total_layers: u32) PlanError!void {
        if (self.pp_world == 0 or self.pp_world > MAX_PP_WORLD) return error.InvalidPpWorld;
        if (self.stage_idx >= self.pp_world) return error.InvalidStageIndex;
        if (self.layer_start >= self.layer_end or self.layer_end > total_layers) return error.InvalidLayerRange;
        if (self.has_embed != (self.stage_idx == 0)) return error.InvalidStageBoundary;
        if (self.has_head != (self.stage_idx + 1 == self.pp_world)) return error.InvalidStageBoundary;
    }
};

/// Declarative tensor/pack-entry naming rules used to filter weights for a single pipeline stage.
/// Any entry matching none of `embed_prefixes`, `head_prefixes`, or `layer_prefixes` is treated
/// as shared/replicated metadata and retained on all stages.
pub const StageEntrySpec = struct {
    embed_prefixes: []const []const u8,
    head_prefixes: []const []const u8,
    layer_prefixes: []const []const u8,
};

/// Parse a global transformer layer index from a tensor/entry name such as
/// `"L12.moe.w13"` (prefix `"L"`), `"layers.12.attn"` (prefix `"layers."`), or
/// `"model.layers.12.mlp"` (prefix `"model.layers."`). Returns `null` if no prefix matches
/// a decimal index followed by `.`.
pub fn parseLayerIndex(name: []const u8, layer_prefixes: []const []const u8) ?u32 {
    for (layer_prefixes) |pfx| {
        if (!std.mem.startsWith(u8, name, pfx)) continue;
        const rest = name[pfx.len..];
        if (rest.len < 2 or rest[0] < '0' or rest[0] > '9') continue;
        var idx_end: usize = 0;
        while (idx_end < rest.len and rest[idx_end] >= '0' and rest[idx_end] <= '9') : (idx_end += 1) {}
        if (idx_end < rest.len and rest[idx_end] == '.') {
            return std.fmt.parseInt(u32, rest[0..idx_end], 10) catch null;
        }
    }
    return null;
}

/// Shared stage-boundary filter: returns whether a named tensor/pack entry belongs to `stage`
/// according to `spec`. Eliminates duplicated boundary checks across model loaders.
pub fn entryBelongsToStage(name: []const u8, stage: StageSlice, spec: StageEntrySpec) bool {
    for (spec.embed_prefixes) |pfx| {
        if (std.mem.startsWith(u8, name, pfx)) return stage.has_embed;
    }
    for (spec.head_prefixes) |pfx| {
        if (std.mem.startsWith(u8, name, pfx)) return stage.has_head;
    }
    if (parseLayerIndex(name, spec.layer_prefixes)) |l_idx| {
        return stage.containsLayer(l_idx);
    }
    return true;
}

/// Return the contiguous per-layer slice `[stage.layer_start .. stage.layer_end]` of `full`.
pub fn sliceStageLayers(comptime T: type, full: []const T, stage: StageSlice) []const T {
    return full[stage.layer_start..stage.layer_end];
}

/// Return the contiguous per-layer page-byte slice assigned to `stage`.
pub fn sliceStagePageBytes(pb_full: []const usize, stage: StageSlice) []const usize {
    return sliceStageLayers(usize, pb_full, stage);
}

/// Relative VRAM/compute weights used by the auto-balanced stage partitioner.
///
/// `embed_cost` is charged to Stage 0 (`embed_tokens`).
/// `head_cost` is charged to Stage `PP-1` (`final_norm + lm_head + spec/draft`).
/// `layer_cost` is charged per layer unless `per_layer_costs` is provided.
pub const LayerCostProfile = struct {
    embed_cost: f64 = 0.0,
    head_cost: f64 = 0.0,
    layer_cost: f64 = 1.0,
    per_layer_costs: ?[]const f64 = null,

    pub fn layerWeight(self: LayerCostProfile, layer_idx: usize) f64 {
        if (self.per_layer_costs) |costs| {
            return costs[layer_idx];
        }
        return self.layer_cost;
    }
};

pub const PlanError = error{
    InvalidTpWorld,
    InvalidPpWorld,
    InvalidGpuCount,
    TopologyMismatch,
    InvalidNumLayers,
    TooManyLayers,
    InvalidCost,
    InvalidSplitsCsv,
    EmptyStage,
    SplitCountMismatch,
    SplitSumMismatch,
    InvalidStageIndex,
    InvalidLayerRange,
    InvalidStageBoundary,
};

pub const StagePlan = struct {
    stages: [MAX_PP_WORLD]StageSlice = undefined,
    stage_costs: [MAX_PP_WORLD]f64 = @splat(0.0),
    tp_world: u32 = 1,
    pp_world: u32 = 1,
    total_layers: u32 = 0,
    is_explicit: bool = false,

    pub fn slice(self: *const StagePlan) []const StageSlice {
        return self.stages[0..self.pp_world];
    }

    pub fn costs(self: *const StagePlan) []const f64 {
        return self.stage_costs[0..self.pp_world];
    }

    pub fn maxStageCost(self: *const StagePlan) f64 {
        var best: f64 = 0.0;
        for (self.stage_costs[0..self.pp_world]) |c| {
            if (c > best) best = c;
        }
        return best;
    }

    /// Returns the GPU indices `[tp_world * stage_idx .. tp_world * (stage_idx + 1)]`
    /// belonging to `stage_idx`.
    pub fn stageGpus(self: *const StagePlan, all_gpus: []const u32, stage_idx: u32) PlanError![]const u32 {
        if (stage_idx >= self.pp_world) return error.InvalidStageIndex;
        const expected = std.math.mul(usize, self.tp_world, self.pp_world) catch return error.TopologyMismatch;
        if (all_gpus.len != expected) return error.TopologyMismatch;
        const start = @as(usize, stage_idx) * @as(usize, self.tp_world);
        return all_gpus[start .. start + @as(usize, self.tp_world)];
    }
};

/// Strict validation that `TP * PP == num_gpus` and bounds are valid.
pub fn validateTopology(tp_world: u32, pp_world: u32, num_gpus: usize) PlanError!void {
    if (tp_world == 0) return error.InvalidTpWorld;
    if (pp_world == 0 or pp_world > MAX_PP_WORLD) return error.InvalidPpWorld;
    if (num_gpus == 0) return error.InvalidGpuCount;
    const expected = std.math.mul(usize, tp_world, pp_world) catch return error.TopologyMismatch;
    if (expected != num_gpus) return error.TopologyMismatch;
}

/// Derive `tp_world` from `num_gpus` and requested `pp_world`, rejecting non-divisible layouts.
pub fn resolveTpWorld(pp_world: u32, num_gpus: usize) PlanError!u32 {
    if (pp_world == 0 or pp_world > MAX_PP_WORLD) return error.InvalidPpWorld;
    if (num_gpus == 0) return error.InvalidGpuCount;
    if (num_gpus % pp_world != 0) return error.TopologyMismatch;
    const tp = num_gpus / pp_world;
    if (tp == 0) return error.InvalidTpWorld;
    return @intCast(tp);
}

/// Parse an explicit `--pp-splits <csv>` layer-count override (e.g. `"14,13,13"`).
/// Every stage must be strictly positive and the entry count must equal `pp_world`.
pub fn parseSplitsCsv(csv: []const u8, pp_world: u32, out_counts: *[MAX_PP_WORLD]u32) PlanError!void {
    if (pp_world == 0 or pp_world > MAX_PP_WORLD) return error.InvalidPpWorld;
    const trimmed_all = std.mem.trim(u8, csv, " \t\r\n");
    if (trimmed_all.len == 0) return error.InvalidSplitsCsv;

    var it = std.mem.splitScalar(u8, trimmed_all, ',');
    var idx: usize = 0;
    while (it.next()) |part| {
        const tok = std.mem.trim(u8, part, " \t\r\n");
        if (tok.len == 0) return error.InvalidSplitsCsv;
        if (idx >= pp_world) return error.SplitCountMismatch;
        const val = std.fmt.parseInt(u32, tok, 10) catch return error.InvalidSplitsCsv;
        if (val == 0) return error.EmptyStage;
        out_counts[idx] = val;
        idx += 1;
    }
    if (idx != pp_world) return error.SplitCountMismatch;
}

fn validateProfile(profile: LayerCostProfile, total_layers: u32) PlanError!void {
    if (!std.math.isFinite(profile.embed_cost) or profile.embed_cost < 0.0) return error.InvalidCost;
    if (!std.math.isFinite(profile.head_cost) or profile.head_cost < 0.0) return error.InvalidCost;
    if (profile.per_layer_costs) |costs| {
        if (costs.len != total_layers) return error.InvalidNumLayers;
        for (costs) |c| {
            if (!std.math.isFinite(c) or c <= 0.0) return error.InvalidCost;
        }
    } else {
        if (!std.math.isFinite(profile.layer_cost) or profile.layer_cost <= 0.0) return error.InvalidCost;
    }
}

fn buildPlanFromCounts(
    counts: []const u32,
    total_layers: u32,
    tp_world: u32,
    pp_world: u32,
    profile: LayerCostProfile,
    is_explicit: bool,
) PlanError!StagePlan {
    var plan = StagePlan{
        .tp_world = tp_world,
        .pp_world = pp_world,
        .total_layers = total_layers,
        .is_explicit = is_explicit,
    };
    var cursor: u32 = 0;
    for (0..pp_world) |s| {
        const cnt = counts[s];
        if (cnt == 0) return error.EmptyStage;
        const next_cursor = std.math.add(u32, cursor, cnt) catch return error.SplitSumMismatch;
        if (next_cursor > total_layers) return error.SplitSumMismatch;
        const has_embed = (s == 0);
        const has_head = (s + 1 == pp_world);
        plan.stages[s] = .{
            .stage_idx = @intCast(s),
            .pp_world = pp_world,
            .layer_start = cursor,
            .layer_end = next_cursor,
            .has_embed = has_embed,
            .has_head = has_head,
        };
        var cost: f64 = 0.0;
        if (has_embed) cost += profile.embed_cost;
        if (has_head) cost += profile.head_cost;
        for (cursor..next_cursor) |l| {
            cost += profile.layerWeight(l);
        }
        plan.stage_costs[s] = cost;
        cursor = next_cursor;
    }
    if (cursor != total_layers) return error.SplitSumMismatch;
    return plan;
}

/// Optimal contiguous minimax partition of `[0, total_layers)` across `pp_world` stages,
/// minimizing `(max_stage_cost, sum_of_squared_stage_costs)` so both peak VRAM and stage
/// imbalance are minimized. Ties prefer slightly heavier earlier stages (`14/13/13` over
/// `13/13/14` when weights are uniform).
pub fn planStages(
    total_layers: u32,
    tp_world: u32,
    pp_world: u32,
    num_gpus: usize,
    profile: LayerCostProfile,
    explicit_splits_csv: ?[]const u8,
) PlanError!StagePlan {
    try validateTopology(tp_world, pp_world, num_gpus);
    if (total_layers == 0 or pp_world > total_layers) return error.InvalidNumLayers;
    try validateProfile(profile, total_layers);

    if (explicit_splits_csv) |csv| {
        const trimmed = std.mem.trim(u8, csv, " \t\r\n");
        if (trimmed.len > 0) {
            var counts: [MAX_PP_WORLD]u32 = @splat(0);
            try parseSplitsCsv(trimmed, pp_world, &counts);
            return buildPlanFromCounts(counts[0..pp_world], total_layers, tp_world, pp_world, profile, true);
        }
    }

    if (pp_world == 1) {
        const counts = [_]u32{total_layers};
        return buildPlanFromCounts(&counts, total_layers, tp_world, pp_world, profile, false);
    }

    const L: usize = @intCast(total_layers);
    const P: usize = @intCast(pp_world);

    // Uniform fast path with zero extra cost on endpoints (exact ceil remainder ordering: 40 -> 14,13,13).
    if (profile.per_layer_costs == null and profile.embed_cost == 0.0 and profile.head_cost == 0.0) {
        var counts: [MAX_PP_WORLD]u32 = @splat(0);
        const base = total_layers / pp_world;
        const rem = total_layers % pp_world;
        for (0..P) |s| {
            counts[s] = base + @as(u32, if (s < rem) 1 else 0);
        }
        return buildPlanFromCounts(counts[0..P], total_layers, tp_world, pp_world, profile, false);
    }

    if (L > MAX_AUTO_LAYERS) return error.TooManyLayers;

    // Prefix sum of layer weights.
    var pref: [MAX_AUTO_LAYERS + 1]f64 = @splat(0.0);
    for (0..L) |l| {
        pref[l + 1] = pref[l] + profile.layerWeight(l);
    }

    // Two-pass exact DP:
    //   Pass 1: minimize bottleneck `max_stage_cost` (exact optimal substructure).
    //   Pass 2: minimize additive `sum_of_squares` subject to `stage_cost <= opt_max + eps`
    //           (exact optimal substructure; avoids dropping prefixes whose slightly higher
    //            intermediate max is dominated by a larger endpoint head/embed cost).
    const inf = std.math.inf(f64);
    const eps = 1e-9;
    var dp_max: [MAX_PP_WORLD][MAX_AUTO_LAYERS + 1]f64 = undefined;
    var dp_sq: [MAX_PP_WORLD][MAX_AUTO_LAYERS + 1]f64 = undefined;
    var parent: [MAX_PP_WORLD][MAX_AUTO_LAYERS + 1]u16 = undefined;

    for (0..P) |s| {
        for (0..L + 1) |i| {
            dp_max[s][i] = inf;
            dp_sq[s][i] = inf;
            parent[s][i] = 0;
        }
    }

    // Pass 1: exact minimax bottleneck.
    for (1..L + 1) |i| {
        if (L - i < P - 1) break;
        dp_max[0][i] = profile.embed_cost + pref[i];
    }
    for (1..P) |s| {
        const is_last = (s + 1 == P);
        const min_end = s + 1;
        const max_end = L - (P - 1 - s);
        const extra = if (is_last) profile.head_cost else 0.0;
        for (min_end..max_end + 1) |i| {
            for (s..i) |k| {
                const prev_max = dp_max[s - 1][k];
                if (!std.math.isFinite(prev_max)) continue;
                const cand_max = @max(prev_max, (pref[i] - pref[k]) + extra);
                if (cand_max < dp_max[s][i]) {
                    dp_max[s][i] = cand_max;
                }
            }
        }
    }
    const opt_max = dp_max[P - 1][L];

    // Pass 2: exact minimum sum-of-squares among all partitions with every stage <= opt_max + eps.
    for (1..L + 1) |i| {
        if (L - i < P - 1) break;
        const c = profile.embed_cost + pref[i];
        if (c <= opt_max + eps) {
            dp_sq[0][i] = c * c;
        }
    }
    for (1..P) |s| {
        const is_last = (s + 1 == P);
        const min_end = s + 1;
        const max_end = L - (P - 1 - s);
        const extra = if (is_last) profile.head_cost else 0.0;
        for (min_end..max_end + 1) |i| {
            for (s..i) |k| {
                const prev_sq = dp_sq[s - 1][k];
                if (!std.math.isFinite(prev_sq)) continue;
                const seg = (pref[i] - pref[k]) + extra;
                if (seg > opt_max + eps) continue;
                const cand_sq = prev_sq + seg * seg;
                // On exact sq tie, larger split point k assigns more layers to earlier stages.
                if (cand_sq <= dp_sq[s][i] + eps) {
                    dp_sq[s][i] = cand_sq;
                    parent[s][i] = @intCast(k);
                }
            }
        }
    }

    var counts: [MAX_PP_WORLD]u32 = @splat(0);
    var end: usize = L;
    var s_rev: usize = P;
    while (s_rev > 0) {
        s_rev -= 1;
        const start: usize = if (s_rev == 0) 0 else parent[s_rev][end];
        counts[s_rev] = @intCast(end - start);
        end = start;
    }

    return buildPlanFromCounts(counts[0..P], total_layers, tp_world, pp_world, profile, false);
}

// ---------------------------------------------------------------------------
// Host unit tests
// ---------------------------------------------------------------------------

test "pp_plan uniform splits across PP=1/2/3/4 and 24/32/40/64/80 layers" {
    const t = std.testing;
    const layer_sets = [_]u32{ 24, 32, 40, 64, 80 };
    const pp_sets = [_]u32{ 1, 2, 3, 4 };

    for (layer_sets) |L| {
        for (pp_sets) |P| {
            const plan = try planStages(L, 1, P, P, .{}, null);
            try t.expectEqual(P, plan.pp_world);
            try t.expectEqual(@as(u32, 1), plan.tp_world);
            try t.expect(!plan.is_explicit);

            var sum: u32 = 0;
            var prev_end: u32 = 0;
            for (plan.slice(), 0..) |st, si| {
                try st.validate(L);
                try t.expectEqual(@as(u32, @intCast(si)), st.stage_idx);
                try t.expectEqual(prev_end, st.layer_start);
                try t.expectEqual(si == 0, st.has_embed);
                try t.expectEqual(si + 1 == P, st.has_head);
                try t.expect(st.layerCount() >= L / P);
                try t.expect(st.layerCount() <= (L + P - 1) / P);
                sum += st.layerCount();
                prev_end = st.layer_end;
            }
            try t.expectEqual(L, sum);
            try t.expectEqual(L, prev_end);
        }
    }

    // Specific uneven split check: 40 layers across PP=3 -> 14 / 13 / 13.
    const p40 = try planStages(40, 1, 3, 3, .{}, null);
    try t.expectEqual(@as(u32, 14), p40.stages[0].layerCount());
    try t.expectEqual(@as(u32, 13), p40.stages[1].layerCount());
    try t.expectEqual(@as(u32, 13), p40.stages[2].layerCount());
    try t.expectEqual(@as(u32, 0), p40.stages[0].layer_start);
    try t.expectEqual(@as(u32, 14), p40.stages[0].layer_end);
    try t.expectEqual(@as(u32, 14), p40.stages[1].layer_start);
    try t.expectEqual(@as(u32, 27), p40.stages[1].layer_end);
    try t.expectEqual(@as(u32, 27), p40.stages[2].layer_start);
    try t.expectEqual(@as(u32, 40), p40.stages[2].layer_end);

    // 32 layers across PP=3 -> 11 / 11 / 10; 80 across PP=3 -> 27 / 27 / 26.
    const p32 = try planStages(32, 1, 3, 3, .{}, null);
    try t.expectEqualSlices(u32, &.{ 11, 11, 10 }, &.{
        p32.stages[0].layerCount(),
        p32.stages[1].layerCount(),
        p32.stages[2].layerCount(),
    });
    const p80 = try planStages(80, 1, 3, 3, .{}, null);
    try t.expectEqualSlices(u32, &.{ 27, 27, 26 }, &.{
        p80.stages[0].layerCount(),
        p80.stages[1].layerCount(),
        p80.stages[2].layerCount(),
    });
}

test "pp_plan VRAM/compute-weighted balancing accounts for embed, head/spec, and heterogeneous layers" {
    const t = std.testing;

    // 40 layers across PP=3 with embed=1.0 layer-eq on stage 0 and head+draft=2.0 on stage 2:
    // Both (14,14,12) -> (15,14,14) and (13,15,12) -> (14,15,14) achieve (max=15, sq=617);
    // deterministic tie-breaker prefers heavier earlier stages -> 14/14/12.
    const weighted = try planStages(40, 1, 3, 3, .{
        .embed_cost = 1.0,
        .head_cost = 2.0,
        .layer_cost = 1.0,
    }, null);
    try t.expectEqual(@as(u32, 14), weighted.stages[0].layerCount());
    try t.expectEqual(@as(u32, 14), weighted.stages[1].layerCount());
    try t.expectEqual(@as(u32, 12), weighted.stages[2].layerCount());
    try t.expectApproxEqAbs(@as(f64, 15.0), weighted.maxStageCost(), 1e-9);

    // With embed=1.5 and head+draft=2.0, (13,15,12) -> (14.5,15.0,14.0) strictly beats (14,14,12).
    const weighted_asym = try planStages(40, 1, 3, 3, .{
        .embed_cost = 1.5,
        .head_cost = 2.0,
        .layer_cost = 1.0,
    }, null);
    try t.expectEqual(@as(u32, 13), weighted_asym.stages[0].layerCount());
    try t.expectEqual(@as(u32, 15), weighted_asym.stages[1].layerCount());
    try t.expectEqual(@as(u32, 12), weighted_asym.stages[2].layerCount());
    try t.expectApproxEqAbs(@as(f64, 15.0), weighted_asym.maxStageCost(), 1e-9);

    // Regression: single-pass (max, sq) DP could drop a prefix with slightly higher intermediate
    // max but strictly lower sum-of-squares when a large head_cost dominates the final bottleneck.
    // Exhaustive oracle check on P=5, L=8 with large head_cost=10 verifies exact global optimum.
    const tricky_layers = [_]f64{ 7.0, 2.0, 3.0, 1.0, 3.0, 2.0, 2.0, 1.0 };
    const tricky_profile = LayerCostProfile{
        .embed_cost = 0.0,
        .head_cost = 10.0,
        .per_layer_costs = &tricky_layers,
    };
    const got = try planStages(8, 1, 5, 5, tricky_profile, null);
    var brute_best_max: f64 = std.math.inf(f64);
    var brute_best_sq: f64 = std.math.inf(f64);
    const L_t: usize = tricky_layers.len;
    for (1..L_t) |c1| {
        for (c1 + 1..L_t) |c2| {
            for (c2 + 1..L_t) |c3| {
                for (c3 + 1..L_t) |c4| {
                    const cuts = [_]usize{ 0, c1, c2, c3, c4, L_t };
                    var mx: f64 = 0.0;
                    var sq: f64 = 0.0;
                    for (0..5) |si| {
                        var sc: f64 = if (si == 4) tricky_profile.head_cost else 0.0;
                        for (cuts[si]..cuts[si + 1]) |li| sc += tricky_layers[li];
                        mx = @max(mx, sc);
                        sq += sc * sc;
                    }
                    if (mx < brute_best_max - 1e-9 or (@abs(mx - brute_best_max) <= 1e-9 and sq < brute_best_sq - 1e-9)) {
                        brute_best_max = mx;
                        brute_best_sq = sq;
                    }
                }
            }
        }
    }
    var got_sq: f64 = 0.0;
    for (got.costs()) |c| got_sq += c * c;
    try t.expectApproxEqAbs(brute_best_max, got.maxStageCost(), 1e-9);
    try t.expectApproxEqAbs(brute_best_sq, got_sq, 1e-9);

    // Equal embed=1.0 and head=1.0 on 40 layers / PP=3 -> 13/14/13 (all stages cost 14.0!).
    const sym_w = try planStages(40, 1, 3, 3, .{
        .embed_cost = 1.0,
        .head_cost = 1.0,
        .layer_cost = 1.0,
    }, null);
    try t.expectEqual(@as(u32, 13), sym_w.stages[0].layerCount());
    try t.expectEqual(@as(u32, 14), sym_w.stages[1].layerCount());
    try t.expectEqual(@as(u32, 13), sym_w.stages[2].layerCount());
    try t.expectApproxEqAbs(@as(f64, 14.0), sym_w.maxStageCost(), 1e-9);

    // Heterogeneous per-layer costs: first 4 layers are 3x heavier than remaining 20 layers.
    var per_l: [24]f64 = @splat(1.0);
    for (0..4) |i| per_l[i] = 3.0;
    const het = try planStages(24, 2, 2, 4, .{
        .per_layer_costs = &per_l,
    }, null);
    // Total cost = 4*3 + 20*1 = 32 -> exact 16/16 split is 8 layers (12+4=16) | 16 layers (16).
    try t.expectEqual(@as(u32, 8), het.stages[0].layerCount());
    try t.expectEqual(@as(u32, 16), het.stages[1].layerCount());
    try t.expectApproxEqAbs(@as(f64, 16.0), het.stage_costs[0], 1e-9);
    try t.expectApproxEqAbs(@as(f64, 16.0), het.stage_costs[1], 1e-9);

    // Hybrid TP=2 x PP=2 GPU slicing helper.
    const gpus = [_]u32{ 1, 2, 3, 4 };
    try t.expectEqualSlices(u32, &.{ 1, 2 }, try het.stageGpus(&gpus, 0));
    try t.expectEqualSlices(u32, &.{ 3, 4 }, try het.stageGpus(&gpus, 1));
    try t.expectError(error.InvalidStageIndex, het.stageGpus(&gpus, 2));
}

test "pp_plan explicit --pp-splits override and strict rejections" {
    const t = std.testing;

    // Valid explicit override with whitespace.
    const exp = try planStages(40, 1, 3, 3, .{}, " 12, 15 , 13 ");
    try t.expect(exp.is_explicit);
    try t.expectEqual(@as(u32, 12), exp.stages[0].layerCount());
    try t.expectEqual(@as(u32, 15), exp.stages[1].layerCount());
    try t.expectEqual(@as(u32, 13), exp.stages[2].layerCount());
    try t.expect(exp.stages[1].containsLayer(12));
    try t.expect(!exp.stages[1].containsLayer(11));
    try t.expectEqual(@as(?u32, 3), exp.stages[1].localLayerIdx(15));
    try t.expectEqual(@as(?u32, null), exp.stages[1].localLayerIdx(30));

    // Full-model helper check.
    const full = StageSlice.fullModel(40);
    try t.expect(full.isFullModel(40));
    try t.expect(!exp.stages[0].isFullModel(40));

    // Invalid inputs.
    try t.expectError(error.InvalidTpWorld, planStages(40, 0, 2, 0, .{}, null));
    try t.expectError(error.InvalidPpWorld, planStages(40, 1, 0, 1, .{}, null));
    try t.expectError(error.InvalidPpWorld, planStages(40, 1, MAX_PP_WORLD + 1, MAX_PP_WORLD + 1, .{}, null));
    try t.expectError(error.TopologyMismatch, planStages(40, 2, 2, 3, .{}, null));
    try t.expectError(error.TopologyMismatch, resolveTpWorld(3, 4));
    try t.expectEqual(@as(u32, 2), try resolveTpWorld(2, 4));
    try t.expectError(error.InvalidNumLayers, planStages(0, 1, 1, 1, .{}, null));
    try t.expectError(error.InvalidNumLayers, planStages(2, 1, 3, 3, .{}, null));
    try t.expectError(error.EmptyStage, planStages(40, 1, 3, 3, .{}, "20,0,20"));
    try t.expectError(error.SplitCountMismatch, planStages(40, 1, 3, 3, .{}, "20,20"));
    try t.expectError(error.SplitCountMismatch, planStages(40, 1, 3, 3, .{}, "10,10,10,10"));
    try t.expectError(error.SplitSumMismatch, planStages(40, 1, 3, 3, .{}, "13,13,13"));
    try t.expectError(error.SplitSumMismatch, planStages(40, 1, 3, 3, .{}, "14,14,14"));
    try t.expectError(error.InvalidSplitsCsv, planStages(40, 1, 3, 3, .{}, "14,abc,13"));
    try t.expectError(error.InvalidSplitsCsv, planStages(40, 1, 3, 3, .{}, "14,,13"));
    try t.expectError(error.InvalidCost, planStages(40, 1, 3, 3, .{ .layer_cost = 0.0 }, null));
    try t.expectError(error.InvalidCost, planStages(40, 1, 3, 3, .{ .embed_cost = -1.0 }, null));
}

test "pp_plan shared stage entry filter and layer slicing across model naming conventions" {
    const t = std.testing;
    const plan = try planStages(40, 1, 3, 3, .{}, null); // [0,14), [14,27), [27,40)
    const s0 = plan.stages[0];
    const s1 = plan.stages[1];
    const s2 = plan.stages[2];

    // Qwen4 naming ("L<n>.")
    const q4_spec = StageEntrySpec{
        .embed_prefixes = &.{"embed."},
        .head_prefixes = &.{ "final_hc.", "lm_head." },
        .layer_prefixes = &.{"L"},
    };
    try t.expect(entryBelongsToStage("embed.row_i8", s0, q4_spec));
    try t.expect(!entryBelongsToStage("embed.row_i8", s1, q4_spec));
    try t.expect(!entryBelongsToStage("lm_head.w", s0, q4_spec));
    try t.expect(entryBelongsToStage("final_hc.norm", s2, q4_spec));
    try t.expect(entryBelongsToStage("L0.moe.w13", s0, q4_spec));
    try t.expect(!entryBelongsToStage("L14.moe.w13", s0, q4_spec));
    try t.expect(entryBelongsToStage("L14.moe.w13", s1, q4_spec));
    try t.expect(!entryBelongsToStage("L27.moe.w13", s1, q4_spec));
    try t.expect(entryBelongsToStage("L39.qsa.k", s2, q4_spec));
    try t.expect(entryBelongsToStage("meta.config_json", s1, q4_spec));
    try t.expectEqual(@as(?u32, null), parseLayerIndex("L_not_a_layer.w", q4_spec.layer_prefixes));

    // Mistral-5 naming ("layers.<n>.") & Glimmer naming ("model.layers.<n>.")
    const m5_spec = StageEntrySpec{
        .embed_prefixes = &.{"tok_embeddings."},
        .head_prefixes = &.{ "norm.", "output.", "lm_head." },
        .layer_prefixes = &.{ "layers.", "model.layers." },
    };
    try t.expect(entryBelongsToStage("tok_embeddings.row_i8", s0, m5_spec));
    try t.expect(!entryBelongsToStage("tok_embeddings.row_i8", s2, m5_spec));
    try t.expect(entryBelongsToStage("output.weight", s2, m5_spec));
    try t.expect(entryBelongsToStage("layers.13.attn", s0, m5_spec));
    try t.expect(entryBelongsToStage("layers.14.attn", s1, m5_spec));
    try t.expect(entryBelongsToStage("model.layers.27.mlp", s2, m5_spec));
    try t.expect(!entryBelongsToStage("model.layers.27.mlp", s1, m5_spec));

    var pb: [40]usize = undefined;
    for (&pb, 0..) |*v, i| v.* = (i + 1) * 64;
    const pb_s1 = sliceStagePageBytes(&pb, s1);
    try t.expectEqual(@as(usize, 13), pb_s1.len);
    try t.expectEqual(pb[14], pb_s1[0]);
    try t.expectEqual(pb[26], pb_s1[12]);

    const tags = [_]u32{ 10, 20, 30, 40 };
    const p2 = try planStages(4, 1, 2, 2, .{}, null);
    try t.expectEqualSlices(u32, &.{ 10, 20 }, sliceStageLayers(u32, &tags, p2.stages[0]));
    try t.expectEqualSlices(u32, &.{ 30, 40 }, sliceStageLayers(u32, &tags, p2.stages[1]));
}
