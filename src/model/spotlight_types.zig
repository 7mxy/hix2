const std = @import("std");

pub const MAX_SPOTLIGHT_PER_HEAD_CTX_TOKENS: usize = 16_384;
pub const MAX_SPOTLIGHT_HEADS: usize = 2048;

pub const SpotlightThinking = enum {
    low,
    med,
    high,
    max,
};

pub const SpotlightHeadWeight = struct {
    layer: u32,
    head: u32,
    weight: f32 = 1.0,
};

pub const SpotlightQuerySlice = struct {
    tokens: []const u32,
    probe_start: usize = 0,
    /// Exclusive end index within `tokens` (`0` = `tokens.len`).
    probe_end: usize = 0,

    pub fn resolvedEnd(self: SpotlightQuerySlice) usize {
        return if (self.probe_end == 0) self.tokens.len else self.probe_end;
    }
};

pub const SpotlightTokenLineWeight = struct {
    /// 0-based index into `lines`.
    line_idx: u32,
    weight: f32,
};

pub const SpotlightTokenLineEntry = struct {
    offset: u32,
    len: u16,
};

pub const SpotlightRequest = struct {
    /// Shared `(chat_prefix + state + source + items)` tokens prefills once.
    prefix_tokens: []const u32,
    ctx_tok_start: usize,
    ctx_tok_end: usize,
    /// 1..32 query/probe suffixes evaluated against `prefix_tokens`.
    queries: []const SpotlightQuerySlice,
    heads: []const SpotlightHeadWeight = &.{},
    thinking: SpotlightThinking = .high,
    per_head: bool = false,
    /// Optional line/item map for engines carrying a calibrated sidecar SpotlightHead (e.g. LFM3).
    num_lines: usize = 0,
    line_entries: []const SpotlightTokenLineEntry = &.{},
    line_weights: []const SpotlightTokenLineWeight = &.{},
};

pub const SpotlightHeadScores = struct {
    layer: u32,
    head: u32,
    token_scores: []f32,
};

pub const SpotlightQueryScores = struct {
    /// Aggregated per-context-token scores (len = ctx_tok_end - ctx_tok_start).
    token_scores: []f32,
    /// Optional calibrated per-item scores in `[0.0, 1.0]` when a sidecar SpotlightHead scored them.
    line_scores: []f32 = &.{},
    /// Optional per-head token scores when `per_head == true`.
    head_scores: []SpotlightHeadScores = &.{},
    /// True when `token_scores` are calibrated per-token probabilities `[0, 1]`
    /// (e.g. ModernBERT token classification) rather than unnormalized attention mass;
    /// Stencil item aggregation then computes per-item probability mean instead of normalizing `sum == 1`.
    scores_are_probabilities: bool = false,
};

pub const SpotlightResult = struct {
    query_scores: []SpotlightQueryScores,

    pub fn deinit(self: *SpotlightResult, allocator: std.mem.Allocator) void {
        for (self.query_scores) |qs| {
            if (qs.token_scores.len > 0) allocator.free(qs.token_scores);
            if (qs.line_scores.len > 0) allocator.free(qs.line_scores);
            for (qs.head_scores) |hs| {
                if (hs.token_scores.len > 0) allocator.free(hs.token_scores);
            }
            if (qs.head_scores.len > 0) allocator.free(qs.head_scores);
        }
        if (self.query_scores.len > 0) allocator.free(self.query_scores);
        self.* = .{ .query_scores = &.{} };
    }
};

/// Accumulates explicit per-head weights in f64 before normalizing by `sum(|w|)`
/// so large finite f32 weights (e.g. multiple `2e38` entries) never overflow `f32`
/// to `inf`/`NaN` during summation and division.
pub fn normalizeHeadWeights(
    allocator: std.mem.Allocator,
    heads: []const SpotlightHeadWeight,
    sub_idx_by_layer: []const ?usize,
    num_sub_layers: usize,
    num_heads_per_layer: usize,
    out_weights: []f32,
) !void {
    if (out_weights.len != num_sub_layers * num_heads_per_layer) return error.InvalidSpotlightRequest;
    const tmp = try allocator.alloc(f64, out_weights.len);
    defer allocator.free(tmp);
    @memset(tmp, 0.0);

    var sum_w: f64 = 0.0;
    for (heads) |hw| {
        if (!std.math.isFinite(hw.weight)) return error.InvalidSpotlightRequest;
        if (hw.layer < sub_idx_by_layer.len and hw.head < num_heads_per_layer) {
            if (sub_idx_by_layer[hw.layer]) |sub_i| {
                if (sub_i < num_sub_layers) {
                    tmp[sub_i * num_heads_per_layer + hw.head] += @as(f64, hw.weight);
                    sum_w += @as(f64, @abs(hw.weight));
                }
            }
        }
    }
    if (!std.math.isFinite(sum_w) or sum_w <= 0.0) return error.InvalidSpotlightRequest;
    const inv_w: f64 = 1.0 / sum_w;
    for (tmp, 0..) |v, i| {
        const scaled: f32 = @floatCast(v * inv_w);
        if (!std.math.isFinite(scaled)) return error.InvalidSpotlightRequest;
        out_weights[i] = scaled;
    }
}

test "normalizeHeadWeights handles large finite weights without f32 overflow" {
    const a = std.testing.allocator;
    const sub_by_layer = [_]?usize{ 0, null, 1 };
    var out: [4]f32 = @splat(0.0);
    const heads = [_]SpotlightHeadWeight{
        .{ .layer = 0, .head = 1, .weight = 2.0e38 },
        .{ .layer = 2, .head = 0, .weight = 2.0e38 },
    };
    try normalizeHeadWeights(a, &heads, &sub_by_layer, 2, 2, &out);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), out[1], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), out[2], 1e-6);
    try std.testing.expectEqual(@as(f32, 0.0), out[0]);
    try std.testing.expectEqual(@as(f32, 0.0), out[3]);

    const bad_non_finite = [_]SpotlightHeadWeight{
        .{ .layer = 0, .head = 0, .weight = std.math.inf(f32) },
    };
    try std.testing.expectError(error.InvalidSpotlightRequest, normalizeHeadWeights(a, &bad_non_finite, &sub_by_layer, 2, 2, &out));

    const zero_sum = [_]SpotlightHeadWeight{
        .{ .layer = 0, .head = 0, .weight = 0.0 },
    };
    try std.testing.expectError(error.InvalidSpotlightRequest, normalizeHeadWeights(a, &zero_sum, &sub_by_layer, 2, 2, &out));
}
