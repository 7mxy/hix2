//! Lossless hybrid `DSpine2` Block-1 + unambiguous suffix/PLD tail extension
//! planner for `m = 1..16` target verification (Wave PR C Zig half).
//!
//! Why hybrid instead of chaining two `DSpine2` blocks:
//! `DSpine2` (`dspine_native.zig`) requires all 11 target-model tapped tensors
//! for the full 128-row window `[pos - 128 .. pos)` and has no self-fed tap
//! path to propose positions `[pos + 7 .. pos + 14]` before Block 1 is verified.
//! Extending a high-confidence Block-1 draft with an unambiguous suffix match
//! from the SAME request's committed token history needs zero synthetic taps,
//! zero VRAM, zero new env vars, and preserves bit-exact greedy parity against
//! `--speculator none` via exact target verification.
//!
//! Gating: `ChainCaps.hip_verify_m16` MUST remain `false` until Wave PR C `.hip`
//! lifts `M=8` caps in `hix2_kir_ds41_fitq2_verify.h` (`entries > 8u`,
//! `m_tokens > 8u`) and `dsv41_rkv_mla.hip` (`slot_m <= 8`).

const std = @import("std");
const suffix_recycle = @import("../../spec/suffix_recycle.zig");

pub const MAX_BASE_DRAFT: usize = 7;
pub const MAX_EXT_DRAFT: usize = 8;
pub const MAX_CHAIN_DRAFT: usize = MAX_BASE_DRAFT + MAX_EXT_DRAFT; // 15 drafts
pub const MAX_CHAIN_VERIFY_ROWS: usize = MAX_CHAIN_DRAFT + 1; // m = 16 rows

/// Hard upper bounds on host suffix lookup work so AQL dispatch stays O(1).
pub const MAX_PROBE_CTX: usize = 64;
pub const MAX_SCAN_WINDOW: usize = 16_384;

pub const ChainCaps = struct {
    /// Explicit capability gate for `m = 9..16` single-seq ordered verification.
    /// Must stay `false` until Wave PR C `.hip` kernel caps are lifted.
    hip_verify_m16: bool = false,
    verify_logits_cap: usize = 8,
    max_verify_tokens: usize = 8,
    window_cap: usize = 8,
    max_chunk: usize = 8,
    /// `rem_gen -| 1` (room for bonus/correction token).
    rem_gen_avail: usize = 0,
    /// `rem_ctx -| 1` (room for bonus/correction token).
    rem_ctx_avail: usize = 0,
    ordered_verify: bool = false,
    /// Cost-model ceiling on total draft tokens (e.g. from `ColdCostEstimator`).
    /// Low-confidence or cold-heavy steps clamp cleanly back to `<= 7` (`m <= 8`).
    cold_cost_cap: usize = MAX_CHAIN_DRAFT,
    /// Minimum matching context tokens preceding `block1_drafts` before emitting
    /// a suffix continuation.
    min_match_len: usize = 3,
    /// Optional line-number-prefix filter reused from `suffix_recycle` so coding
    /// edits match tool-output history whose lines carry `12: ` / `42 | ` prefixes.
    /// `null` preserves exact raw token matching.
    line_prefix_filter: ?suffix_recycle.LinePrefixTokenFilter = null,
};

pub const ChainPlan = struct {
    base_len: usize = 0,
    ext_len: usize = 0,
    total_draft: usize = 0,
    verify_rows: usize = 1,
    used_suffix_ext: bool = false,
};

pub const ChainVerifyResult = struct {
    n_accepted: usize,
    bonus_or_fix_tok: u32,
};

/// Maximum verification rows permitted under current hardware/kernel caps.
pub fn maxVerifyRows(caps: ChainCaps) usize {
    const hw_cap: usize = if (caps.hip_verify_m16) MAX_CHAIN_VERIFY_ROWS else (MAX_BASE_DRAFT + 1);
    return @min(
        hw_cap,
        @min(
            caps.verify_logits_cap,
            @min(caps.max_verify_tokens, @min(caps.window_cap, caps.max_chunk)),
        ),
    );
}

/// Searches `history` (committed tokens ending at `anchor`) for the longest
/// unambiguous continuation matching `[..ctx..., anchor, block1_drafts...]`.
///
/// If multiple historical sites tie for the best context match length, keeps
/// only the prefix where ALL tied sites agree on the next extension token.
/// Zero allocations, bounded scan (`MAX_SCAN_WINDOW`, `MAX_PROBE_CTX`).
pub fn lookupSuffixExtension(
    history: []const u32,
    anchor: u32,
    block1_drafts: []const u32,
    max_ext: usize,
    min_match_len: usize,
    out_ext: []u32,
) usize {
    const cap = @min(max_ext, @min(out_ext.len, MAX_EXT_DRAFT));
    if (cap == 0 or block1_drafts.len == 0 or min_match_len == 0) return 0;
    if (history.len < min_match_len + 1) return 0;
    if (history[history.len - 1] != anchor) return 0;

    // Last index `i` where `history[i .. i + b1_len] == block1_drafts` and at least
    // 1 extension token `history[i + b1_len]` exists strictly before `history.len`.
    const b1_len = block1_drafts.len;
    const end_exclusive = history.len - 1;
    if (end_exclusive <= b1_len + min_match_len) return 0;

    const scan_min: usize = if (end_exclusive > MAX_SCAN_WINDOW)
        end_exclusive - MAX_SCAN_WINDOW
    else
        min_match_len;
    const start_lo: usize = @max(min_match_len, scan_min);
    const max_i: usize = end_exclusive - b1_len - 1;
    if (max_i < start_lo) return 0;

    var best_matched: usize = min_match_len - 1;
    var best_len: usize = 0;
    var best_buf: [MAX_EXT_DRAFT]u32 = @splat(0);
    const ctx_end = history.len - 1; // index just before `anchor`

    var i: usize = max_i;
    while (true) {
        if (history[i] == block1_drafts[0] and
            history[i - 1] == anchor and
            std.mem.eql(u32, history[i .. i + b1_len], block1_drafts))
        {
            const max_ctx = @min(@min(i - 1, ctx_end), MAX_PROBE_CTX);
            var matched: usize = 1; // anchor already matched at history[i - 1]
            while (matched < max_ctx + 1 and
                history[i - 1 - matched] == history[ctx_end + 1 - 1 - matched])
            {
                matched += 1;
            }
            if (matched >= min_match_len and matched >= best_matched) {
                const avail_ext = @min(cap, end_exclusive - (i + b1_len));
                if (avail_ext > 0) {
                    const cand = history[i + b1_len ..][0..avail_ext];
                    if (matched > best_matched) {
                        best_matched = matched;
                        best_len = avail_ext;
                        @memcpy(best_buf[0..avail_ext], cand);
                    } else {
                        // Tied best context match: keep only unanimous prefix.
                        var agree: usize = 0;
                        const lim = @min(best_len, avail_ext);
                        while (agree < lim and best_buf[agree] == cand[agree]) : (agree += 1) {}
                        best_len = agree;
                    }
                }
            }
        }
        if (i == start_lo) break;
        i -= 1;
    }

    if (best_len > 0) {
        @memcpy(out_ext[0..best_len], best_buf[0..best_len]);
    }
    return best_len;
}

/// Zero-allocation line-number-stripped suffix lookup over `history` (bounded by
/// `MAX_SCAN_WINDOW` and `MAX_PROBE_CTX`). Reuses `suffix_recycle`'s line-prefix
/// matcher and monotonicity check so coding-agent file edits preserve matches
/// when tool outputs carry `12: ` / `  42 | ` / `123\t` line prefixes.
///
/// Only the host draft lookup skips prefixes; the caller's KV/history tokens
/// remain untouched and target verification keeps outputs 100% lossless.
pub fn lookupSuffixExtensionLineStripped(
    history: []const u32,
    anchor: u32,
    block1_drafts: []const u32,
    max_ext: usize,
    min_match_len: usize,
    filter: suffix_recycle.LinePrefixTokenFilter,
    out_ext: []u32,
) usize {
    const cap = @min(max_ext, @min(out_ext.len, MAX_EXT_DRAFT));
    if (cap == 0 or block1_drafts.len == 0 or min_match_len == 0) return 0;
    if (history.len < min_match_len + 1) return 0;
    if (history[history.len - 1] != anchor) return 0;

    // Limit scan strictly to the trailing MAX_SCAN_WINDOW slice.
    const scan_start: usize = if (history.len > MAX_SCAN_WINDOW)
        history.len - MAX_SCAN_WINDOW
    else
        0;
    const scan_slice = history[scan_start..];
    if (filter.require_monotonic and !suffix_recycle.hasMonotonicLineNumberTokens(scan_slice, filter)) {
        return lookupSuffixExtension(history, anchor, block1_drafts, max_ext, min_match_len, out_ext);
    }

    // Strip line-number prefixes from the bounded trailing query context ending
    // immediately before `anchor` (up to `MAX_PROBE_CTX` normalized tokens).
    var rev_query: [MAX_PROBE_CTX]u32 = undefined;
    var q_len: usize = 0;
    {
        // Strip the current query tail ending at `history.len - 1` (before anchor).
        var q_buf: [MAX_PROBE_CTX * 2]u32 = undefined;
        const q_raw_start = if (scan_slice.len - 1 > q_buf.len) scan_slice.len - 1 - q_buf.len else 0;
        const q_raw = scan_slice[q_raw_start .. scan_slice.len - 1];
        var q_norm_len: usize = 0;
        var at_bol = (q_raw_start == 0) or filter.is_newline(filter.ctx, scan_slice[q_raw_start - 1]);
        var qi: usize = 0;
        while (qi < q_raw.len) {
            if (at_bol) {
                if (suffix_recycle.matchLinePrefixTokenSpan(q_raw, qi, filter)) |sp| {
                    qi += sp.len;
                    at_bol = false;
                    continue;
                }
            }
            const tok = q_raw[qi];
            if (q_norm_len < q_buf.len) {
                q_buf[q_norm_len] = tok;
                q_norm_len += 1;
            } else {
                std.mem.copyForwards(u32, q_buf[0 .. q_buf.len - 1], q_buf[1..q_buf.len]);
                q_buf[q_buf.len - 1] = tok;
            }
            at_bol = filter.is_newline(filter.ctx, tok);
            qi += 1;
        }
        q_len = @min(q_norm_len, MAX_PROBE_CTX);
        for (0..q_len) |k| rev_query[k] = q_buf[q_norm_len - 1 - k];
    }

    // Stream forward across `scan_slice[0 .. scan_slice.len - 1]` skipping line
    // prefixes while tracking a ring of the last `MAX_PROBE_CTX + 1` body tokens
    // and matching `[anchor, block1_drafts...]` directly.
    const b1_len = block1_drafts.len;
    const end_exc = scan_slice.len - 1;
    var best_matched: usize = min_match_len - 1;
    var best_len: usize = 0;
    var best_buf: [MAX_EXT_DRAFT]u32 = @splat(0);

    var ctx_ring: [MAX_PROBE_CTX]u32 = undefined;
    var ctx_count: usize = 0;
    var ctx_head: usize = 0; // next write slot
    var body_at_bol = true;
    var idx: usize = 0;
    while (idx < end_exc) {
        if (body_at_bol) {
            if (suffix_recycle.matchLinePrefixTokenSpan(scan_slice, idx, filter)) |sp| {
                idx += sp.len;
                body_at_bol = false;
                continue;
            }
        }
        const tok = scan_slice[idx];
        if (tok == anchor) {
            // Try matching `block1_drafts` starting right after `idx` (skipping prefixes).
            var p = idx + 1;
            var p_bol = filter.is_newline(filter.ctx, tok);
            var b_matched: usize = 0;
            while (b_matched < b1_len and p < end_exc) {
                if (p_bol) {
                    if (suffix_recycle.matchLinePrefixTokenSpan(scan_slice, p, filter)) |sp| {
                        p += sp.len;
                        p_bol = false;
                        continue;
                    }
                }
                if (scan_slice[p] != block1_drafts[b_matched]) break;
                p_bol = filter.is_newline(filter.ctx, scan_slice[p]);
                p += 1;
                b_matched += 1;
            }
            if (b_matched == b1_len) {
                var matched: usize = 1; // anchor matched
                const max_ctx = @min(ctx_count, q_len);
                while (matched - 1 < max_ctx) : (matched += 1) {
                    const ring_idx = (ctx_head + MAX_PROBE_CTX - matched) % MAX_PROBE_CTX;
                    if (ctx_ring[ring_idx] != rev_query[matched - 1]) break;
                }
                if (matched >= min_match_len and matched >= best_matched) {
                    var cand: [MAX_EXT_DRAFT]u32 = undefined;
                    var cand_len: usize = 0;
                    var e = p;
                    var e_bol = p_bol;
                    while (cand_len < cap and e < end_exc) {
                        if (e_bol) {
                            if (suffix_recycle.matchLinePrefixTokenSpan(scan_slice, e, filter)) |sp| {
                                e += sp.len;
                                e_bol = false;
                                continue;
                            }
                        }
                        const etok = scan_slice[e];
                        cand[cand_len] = etok;
                        cand_len += 1;
                        e_bol = filter.is_newline(filter.ctx, etok);
                        e += 1;
                    }
                    if (cand_len > 0) {
                        if (matched > best_matched) {
                            best_matched = matched;
                            best_len = cand_len;
                            @memcpy(best_buf[0..cand_len], cand[0..cand_len]);
                        } else {
                            var agree: usize = 0;
                            const lim = @min(best_len, cand_len);
                            while (agree < lim and best_buf[agree] == cand[agree]) : (agree += 1) {}
                            best_len = agree;
                        }
                    }
                }
            }
        }
        ctx_ring[ctx_head] = tok;
        ctx_head = (ctx_head + 1) % MAX_PROBE_CTX;
        if (ctx_count < MAX_PROBE_CTX) ctx_count += 1;
        body_at_bol = filter.is_newline(filter.ctx, tok);
        idx += 1;
    }

    if (best_len > 0) {
        @memcpy(out_ext[0..best_len], best_buf[0..best_len]);
    }
    return best_len;
}

/// Plans a lossless chained draft (`base + optional suffix tail`) strictly within
/// hardware, context, generation, confidence, and cold-cost ceilings.
pub fn planChainedDraft(
    history: []const u32,
    anchor: u32,
    block1_drafts: []const u32,
    block1_confident: bool,
    caps: ChainCaps,
    out_drafts: *[MAX_CHAIN_DRAFT]u32,
) ChainPlan {
    const vrows_cap = maxVerifyRows(caps);
    const max_draft_by_rows = vrows_cap -| 1;
    const max_draft_avail = @min(
        max_draft_by_rows,
        @min(caps.rem_gen_avail, @min(caps.rem_ctx_avail, caps.cold_cost_cap)),
    );
    const base_len = @min(block1_drafts.len, @min(MAX_BASE_DRAFT, max_draft_avail));
    if (base_len == 0) return .{};
    @memcpy(out_drafts[0..base_len], block1_drafts[0..base_len]);

    var ext_len: usize = 0;
    const can_extend = caps.hip_verify_m16 and
        caps.ordered_verify and
        block1_confident and
        base_len == MAX_BASE_DRAFT and
        max_draft_avail > base_len;
    if (can_extend) {
        const want_ext = @min(MAX_EXT_DRAFT, max_draft_avail - base_len);
        ext_len = if (caps.line_prefix_filter) |filter|
            lookupSuffixExtensionLineStripped(
                history,
                anchor,
                out_drafts[0..base_len],
                want_ext,
                caps.min_match_len,
                filter,
                out_drafts[base_len .. base_len + want_ext],
            )
        else
            lookupSuffixExtension(
                history,
                anchor,
                out_drafts[0..base_len],
                want_ext,
                caps.min_match_len,
                out_drafts[base_len .. base_len + want_ext],
            );
    }

    const total = base_len + ext_len;
    return .{
        .base_len = base_len,
        .ext_len = ext_len,
        .total_draft = total,
        .verify_rows = total + 1,
        .used_suffix_ext = ext_len > 0,
    };
}

/// Exact greedy rejection sampling over `1..15` chained drafts (`m = 2..16`).
/// `verify_argmax.len` must equal `drafts.len + 1`.
pub fn verifyGreedyChain(drafts: []const u32, verify_argmax: []const u32) ChainVerifyResult {
    std.debug.assert(verify_argmax.len == drafts.len + 1);
    var acc: usize = 0;
    while (acc < drafts.len and verify_argmax[acc] == drafts[acc]) : (acc += 1) {}
    return .{
        .n_accepted = acc,
        .bonus_or_fix_tok = verify_argmax[acc],
    };
}

test "d7_chain respects hip_verify_m16 gate, confidence gate, and cold_cost_cap" {
    const t = std.testing;
    const b1 = [_]u32{ 10, 11, 12, 13, 14, 15, 16 };
    const ext = [_]u32{ 17, 18, 19, 20, 21, 22, 23, 24 };
    const ctx = [_]u32{ 1, 2, 3, 4 };
    const anchor: u32 = 5;
    const history = ctx ++ [_]u32{anchor} ++ b1 ++ ext ++ [_]u32{99} ++ ctx ++ [_]u32{anchor};

    var out: [MAX_CHAIN_DRAFT]u32 = undefined;

    // Gate OFF: strictly capped at m = 8 even with perfect suffix match.
    const gated_off = planChainedDraft(&history, anchor, &b1, true, .{
        .hip_verify_m16 = false,
        .verify_logits_cap = 16,
        .max_verify_tokens = 16,
        .window_cap = 16,
        .max_chunk = 16,
        .rem_gen_avail = 64,
        .rem_ctx_avail = 64,
        .ordered_verify = true,
    }, &out);
    try t.expectEqual(@as(usize, 7), gated_off.base_len);
    try t.expectEqual(@as(usize, 0), gated_off.ext_len);
    try t.expectEqual(@as(usize, 8), gated_off.verify_rows);
    try t.expect(!gated_off.used_suffix_ext);

    // Gate ON + confident + full caps: extends to full 7 + 8 = 15 drafts (m = 16).
    const full = planChainedDraft(&history, anchor, &b1, true, .{
        .hip_verify_m16 = true,
        .verify_logits_cap = 16,
        .max_verify_tokens = 16,
        .window_cap = 16,
        .max_chunk = 16,
        .rem_gen_avail = 64,
        .rem_ctx_avail = 64,
        .ordered_verify = true,
    }, &out);
    try t.expectEqual(@as(usize, 7), full.base_len);
    try t.expectEqual(@as(usize, 8), full.ext_len);
    try t.expectEqual(@as(usize, 15), full.total_draft);
    try t.expectEqual(@as(usize, 16), full.verify_rows);
    try t.expect(full.used_suffix_ext);
    try t.expectEqualSlices(u32, &(b1 ++ ext), out[0..15]);

    // Low-confidence Block 1 or non-ordered verify never extends.
    const low_conf = planChainedDraft(&history, anchor, &b1, false, .{
        .hip_verify_m16 = true,
        .verify_logits_cap = 16,
        .max_verify_tokens = 16,
        .window_cap = 16,
        .max_chunk = 16,
        .rem_gen_avail = 64,
        .rem_ctx_avail = 64,
        .ordered_verify = true,
    }, &out);
    try t.expectEqual(@as(usize, 0), low_conf.ext_len);
    try t.expectEqual(@as(usize, 8), low_conf.verify_rows);

    // Shortened Block 1 (< 7) never extends.
    const short_b1 = planChainedDraft(&history, anchor, b1[0..5], true, .{
        .hip_verify_m16 = true,
        .verify_logits_cap = 16,
        .max_verify_tokens = 16,
        .window_cap = 16,
        .max_chunk = 16,
        .rem_gen_avail = 64,
        .rem_ctx_avail = 64,
        .ordered_verify = true,
    }, &out);
    try t.expectEqual(@as(usize, 5), short_b1.base_len);
    try t.expectEqual(@as(usize, 0), short_b1.ext_len);

    // Cold-cost cap clamps cold-heavy steps back to <= 7 drafts (m <= 8).
    const cold = planChainedDraft(&history, anchor, &b1, true, .{
        .hip_verify_m16 = true,
        .verify_logits_cap = 16,
        .max_verify_tokens = 16,
        .window_cap = 16,
        .max_chunk = 16,
        .rem_gen_avail = 64,
        .rem_ctx_avail = 64,
        .ordered_verify = true,
        .cold_cost_cap = 7,
    }, &out);
    try t.expectEqual(@as(usize, 7), cold.total_draft);
    try t.expectEqual(@as(usize, 8), cold.verify_rows);
    try t.expect(!cold.used_suffix_ext);

    // Remaining generation / context cap clamps cleanly inside m = 9..16.
    const clamped = planChainedDraft(&history, anchor, &b1, true, .{
        .hip_verify_m16 = true,
        .verify_logits_cap = 16,
        .max_verify_tokens = 16,
        .window_cap = 16,
        .max_chunk = 16,
        .rem_gen_avail = 11,
        .rem_ctx_avail = 64,
        .ordered_verify = true,
    }, &out);
    try t.expectEqual(@as(usize, 4), clamped.ext_len);
    try t.expectEqual(@as(usize, 12), clamped.verify_rows);
}

test "d7_chain lookupSuffixExtension keeps only unanimous prefix on ties" {
    const t = std.testing;
    const b1 = [_]u32{ 10, 11, 12, 13, 14, 15, 16 };
    const ctx = [_]u32{ 1, 2, 3 };
    const anchor: u32 = 4;
    // Two equal-context matches agree on [17, 18] and diverge on token 2 (19 vs 99).
    const history = ctx ++ [_]u32{anchor} ++ b1 ++ [_]u32{ 17, 18, 19, 20 } ++
        [_]u32{0} ++
        ctx ++ [_]u32{anchor} ++ b1 ++ [_]u32{ 17, 18, 99, 88 } ++
        [_]u32{7} ++ ctx ++ [_]u32{anchor};
    var ext_out: [MAX_EXT_DRAFT]u32 = undefined;
    const n = lookupSuffixExtension(&history, anchor, &b1, 8, 3, &ext_out);
    try t.expectEqual(@as(usize, 2), n);
    try t.expectEqualSlices(u32, &.{ 17, 18 }, ext_out[0..2]);

    // Longer unique context strictly beats shorter conflicting context.
    const long_ctx = [_]u32{ 9, 1, 2, 3 };
    const history_unique = ctx ++ [_]u32{anchor} ++ b1 ++ [_]u32{ 50, 51, 52 } ++
        [_]u32{0} ++
        long_ctx ++ [_]u32{anchor} ++ b1 ++ [_]u32{ 60, 61, 62, 63 } ++
        [_]u32{7} ++ long_ctx ++ [_]u32{anchor};
    const nu = lookupSuffixExtension(&history_unique, anchor, &b1, 4, 3, &ext_out);
    try t.expectEqual(@as(usize, 4), nu);
    try t.expectEqualSlices(u32, &.{ 60, 61, 62, 63 }, ext_out[0..4]);
}

test "d7_chain verifyGreedyChain matches step-by-step target decoding across m=2..16" {
    const t = std.testing;
    var prng = std.Random.DefaultPrng.init(0xD7_C4A1_0016);
    const rng = prng.random();
    for (1..MAX_CHAIN_DRAFT + 1) |k| {
        for (0..k + 1) |mismatch_at| {
            var drafts: [MAX_CHAIN_DRAFT]u32 = undefined;
            var target_argmax: [MAX_CHAIN_VERIFY_ROWS]u32 = undefined;
            for (0..k) |j| {
                drafts[j] = rng.intRangeAtMost(u32, 1, 1000);
                target_argmax[j] = if (j < mismatch_at) drafts[j] else drafts[j] + 5000;
            }
            target_argmax[k] = 424242;
            const vr = verifyGreedyChain(drafts[0..k], target_argmax[0 .. k + 1]);
            try t.expectEqual(mismatch_at, vr.n_accepted);
            try t.expectEqual(target_argmax[mismatch_at], vr.bonus_or_fix_tok);
        }
    }
}

test "d7_chain lookupSuffixExtensionLineStripped matches shifted tool output to raw code edits" {
    const t = std.testing;
    const NL: u32 = 999;
    const SEP: u32 = 998;
    const SP: u32 = 997;
    const IND: u32 = 996;
    const filter: suffix_recycle.LinePrefixTokenFilter = .{
        .is_newline = struct {
            fn f(_: ?*const anyopaque, tok: u32) bool {
                return tok == NL;
            }
        }.f,
        .is_digit = struct {
            fn f(_: ?*const anyopaque, tok: u32) bool {
                return tok >= 100 and tok <= 109;
            }
        }.f,
        .is_sep = struct {
            fn f(_: ?*const anyopaque, tok: u32) bool {
                return tok == SEP;
            }
        }.f,
        .is_space = struct {
            fn f(_: ?*const anyopaque, tok: u32) bool {
                return tok == SP;
            }
        }.f,
        .is_indent = struct {
            fn f(_: ?*const anyopaque, tok: u32) bool {
                return tok == IND;
            }
        }.f,
        .require_monotonic = true,
        .parse_digit = struct {
            fn f(_: ?*const anyopaque, tok: u32) ?u8 {
                return if (tok >= 100 and tok <= 109) @intCast(tok - 100) else null;
            }
        }.f,
    };

    const b1 = [_]u32{ 20, 21, 22, NL, 23, 24, 25 };
    const history = [_]u32{
        // Tool output with monotonic line numbers 12:, 13:, 14:
        IND, 101, 102, SEP, SP,  1,   2,  3,  NL,
        IND, 101, 103, SEP, SP,  20,  21, 22, NL,
        IND, 101, 104, SEP, SP,  23,  24, 25, 30,
        31,  NL,  IND, 101, 105, SEP, SP, 32, 33,
        NL,
        // Separator then raw unnumbered code edit context `[1, 2, 3, NL]`
         777, 1,   2,   3,   NL,
    };
    var ext_out: [MAX_EXT_DRAFT]u32 = undefined;
    // Raw lookup fails because line prefixes sit between NL and body tokens.
    try t.expectEqual(@as(usize, 0), lookupSuffixExtension(&history, NL, &b1, 8, 3, &ext_out));
    // Line-stripped lookup skips `14:` / `15:` prefixes and recovers all 6 body
    // tokens (plus trailing separator tokens when `max_ext = 8`).
    const n6 = lookupSuffixExtensionLineStripped(&history, NL, &b1, 6, 3, filter, &ext_out);
    try t.expectEqual(@as(usize, 6), n6);
    try t.expectEqualSlices(u32, &.{ 30, 31, NL, 32, 33, NL }, ext_out[0..n6]);

    // End-to-end through planChainedDraft when hip_verify_m16 is enabled.
    var chain_out: [MAX_CHAIN_DRAFT]u32 = undefined;
    const plan = planChainedDraft(&history, NL, &b1, true, .{
        .hip_verify_m16 = true,
        .verify_logits_cap = 16,
        .max_verify_tokens = 16,
        .window_cap = 16,
        .max_chunk = 16,
        .rem_gen_avail = 64,
        .rem_ctx_avail = 64,
        .ordered_verify = true,
        .line_prefix_filter = filter,
    }, &chain_out);
    try t.expectEqual(@as(usize, 7), plan.base_len);
    try t.expectEqual(@as(usize, 8), plan.ext_len);
    try t.expectEqual(@as(usize, 15), plan.total_draft);
    try t.expect(plan.used_suffix_ext);
    try t.expectEqualSlices(u32, &.{ 30, 31, NL, 32, 33, NL, 777, 1 }, chain_out[7..15]);

    // Non-monotonic numbered lines (1: / 5:) fall back to raw matching untouched.
    const non_mono = [_]u32{
        101, SEP, SP, 1,  2,   3,  NL,
        105, SEP, SP, 20, 21,  22, NL,
        23,  24,  25, 30, 777, 1,  2,
        3,   NL,
    };
    try t.expectEqual(@as(usize, 0), lookupSuffixExtensionLineStripped(&non_mono, NL, &b1, 8, 3, filter, &ext_out));
}
