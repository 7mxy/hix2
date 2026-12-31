//! Shared pure-lossless sparse-attention dense causal bypass predicates (`Wave B2`, `P0 #4`).
//!
//! When the visible causal context length fits inside the sparse attention budget,
//! top-k indexing selects every visible key identically — skipping the indexer
//! score/top-k pass is **100% mathematically lossless** across `Qwen4` QSA,
//! `Mistral-5` DSA, and `DeepSeek-V4.1` sparse MLA.

const std = @import("std");

/// Exact context-length ceiling where every query has `n_vis <= max_sel`, so dense
/// causal QSA attention is bit-identical to top-k compressed-block selection.
pub fn qsaDenseExactLimit(eff_budget: u32, compress_ratio: u32) u32 {
    const comp = @max(@as(u32, 1), compress_ratio);
    const max_sel = @max(@as(u32, 1), eff_budget / comp);
    return max_sel * comp + (comp - 1);
}

/// Returns whether QSA block selection is required at `seq_len_total`.
/// When `shared_topk_enabled` is true, dense exact bypass extends through
/// `qsaDenseExactLimit(eff_budget, compress_ratio)` (e.g. `2051` for `2048/4`).
pub fn qsaUseSparseForSeqLen(
    seq_len_total: u32,
    eff_budget: u32,
    compress_ratio: u32,
    shared_topk_enabled: bool,
) bool {
    const limit = if (shared_topk_enabled)
        qsaDenseExactLimit(eff_budget, compress_ratio)
    else
        eff_budget;
    return seq_len_total > limit;
}

/// Returns whether `Mistral-5` DSA top-k selection is required at `eff_end`.
pub fn dsaUseSparse(eff_end: u32, dsa_topk: u32) bool {
    return eff_end > dsa_topk;
}

/// Returns whether `DeepSeek-V4.1` MLA indexer top-k selection is required
/// when `causal_rows` compressed KV rows are visible and budget is `idx_topk`.
pub fn mlaUseSparse(causal_rows: u32, idx_topk: u32) bool {
    return causal_rows > idx_topk;
}

test "sparse_bypass exact thresholds across QSA, DSA, and MLA" {
    try std.testing.expectEqual(@as(u32, 2051), qsaDenseExactLimit(2048, 4));
    try std.testing.expectEqual(@as(u32, 2051), qsaDenseExactLimit(2049, 4));
    try std.testing.expectEqual(@as(u32, 2048), qsaDenseExactLimit(2048, 1));
    try std.testing.expectEqual(@as(u32, 2048), qsaDenseExactLimit(2048, 0));

    try std.testing.expect(!qsaUseSparseForSeqLen(2048, 2048, 4, false));
    try std.testing.expect(qsaUseSparseForSeqLen(2049, 2048, 4, false));
    try std.testing.expect(!qsaUseSparseForSeqLen(2051, 2048, 4, true));
    try std.testing.expect(qsaUseSparseForSeqLen(2052, 2048, 4, true));

    try std.testing.expect(!dsaUseSparse(2048, 2048));
    try std.testing.expect(dsaUseSparse(2049, 2048));

    try std.testing.expect(!mlaUseSparse(2048, 2048));
    try std.testing.expect(mlaUseSparse(2049, 2048));
}
