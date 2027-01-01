const std = @import("std");
const common = @import("common.zig");

pub const SamplingParams = struct {
    max_tokens: u32 = 32,
    temperature: f32 = 0.0,
    top_p: f32 = 1.0,
    top_k: u32 = 0,
    seed: u64 = 0,
    stream: bool = false,
    /// Optional prefix-affinity hash derived from `prompt_cache_key` (null when unset).
    prompt_cache_key_hash: ?u64 = null,
    /// Speech output (LFM3-Omni): 0 = text only, 1 = interleaved text + audio, 2 = audio only (TTS).
    speech: u8 = 0,
    /// Optional per-request weightle.ss GLP steering alpha override (null = server default, 0.0 = disable).
    steer_alpha: ?f32 = null,
    /// Return per-token log-probability info for generated tokens.
    logprobs: bool = false,
    /// Number of top candidate tokens (0..20) to return per generated token.
    top_logprobs: u16 = 0,
    /// FITQ2 benchmark override. Zero requests target-only decoding.
    hix2_draft_depth: ?u8 = null,
    /// FITQ2 benchmark override. Zero reads all cold weights in place.
    hix2_fitq2_stage_min_uses: ?u8 = null,
    hix2_fitq2_mask_copy: bool = false,
    hix2_fitq2_pair_issue: bool = false,
    hix2_fitq2_tail_cone: bool = false,
    hix2_fitq2_taper: bool = false,
    hix2_fitq2_shared_tail: bool = false,
    hix2_fitq2_copy_blocks: u8 = 16,
    hix2_fitq2_pipelined_copy: bool = false,
    hix2_fitq2_adaptive_loan: bool = false,
    hix2_fitq2_host_reduce: bool = false,
    hix2_fitq2_tile_verify: bool = false,
    hix2_fitq2_plain8: bool = false,
    hix2_fitq2_reuse8: bool = false,
    hix2_fitq2_row_select: bool = false,
    hix2_fitq2_score_prefix: bool = false,
    hix2_fitq2_joint_profile: bool = false,
    hix2_fitq2_byte_cache: bool = false,
    hix2_fitq2_gate_first: bool = false,
    hix2_fitq2_resident_first: bool = false,
    hix2_fitq2_frequency: bool = false,
    hix2_fitq2_align_tail: bool = false,
    hix2_fitq2_round_hint: bool = false,
    hix2_fitq2_sixth: bool = false,
    hix2_fitq2_draft_stats: bool = false,
    hix2_fitq2_joint: bool = false,
    hix2_fitq2_joint16: bool = false,
    hix2_fitq2_joint24: bool = false,
    hix2_fitq2_vary_depth: bool = false,
    hix2_fitq2_score_floor: u8 = 0,
    hix2_d7_min_confidence: u8 = 0,
    hix2_d7_ordered_pairs: bool = false,
    hix2_fitq2_wide_prefill: bool = false,
    hix2_fitq2_joint_shardq: bool = false,
    hix2_fitq2_check_joint_mla: bool = false,
    hix2_fitq2_joint_mla: bool = false,
    hix2_fitq2_drain: bool = false,
    hix2_fitq2_mixed_budget: bool = false,
    hix2_fitq2_mixed_floor: bool = false,
    hix2_fitq2_mixed_start: u16 = 0,
    hix2_fitq2_yield_tail: bool = false,
    hix2_fitq2_pair_prefix: bool = false,
    hix2_fitq2_pair_overlap: bool = false,
    hix2_fitq2_pair_trace: bool = false,
    hix2_fitq2_prefix_kv_only: bool = false,
    hix2_fitq2_pf_overlap: bool = false,
    hix2_fitq2_pf_fences: bool = false,
    hix2_fitq2_pf_early: bool = false,
    hix2_fitq2_engram_cache: bool = false,
    hix2_fitq2_engram_parallel: bool = false,
    hix2_fitq2_engram_wide: bool = false,
    hix2_fitq2_engram_dual: bool = false,
    hix2_fitq2_preserve_hot: bool = false,
    hix2_fitq2_narrow_index: bool = false,
    hix2_fitq2_gate_norm: bool = false,
    hix2_fitq2_limit_gate: bool = false,
    hix2_fitq2_align_group: bool = false,
    hix2_fitq2_rope_batch: bool = false,
    hix2_fitq2_draft_batch: bool = false,
    hix2_fitq2_draft_three: bool = false,
    hix2_fitq2_check_draft_batch: bool = false,
    hix2_fitq2_group_index: bool = false,
    hix2_fitq2_grid24: bool = false,
    hix2_fitq2_head24: bool = false,
    hix2_fitq2_seed_tail: bool = false,
    hix2_fitq2_check_index: bool = false,
    hix2_fitq2_expert48: bool = false,
    hix2_fitq2_compact_groups: bool = false,
    hix2_fitq2_defer_engram: bool = false,
    hix2_fitq2_profile_copy: bool = false,
};

pub const TopLogprob = struct {
    token_id: u32,
    logprob: f32,
    /// 1-indexed rank across the full vocabulary (1 = highest probability).
    rank: u32 = 1,
};

pub const PromptLogprobPos = struct {
    token_id: u32,
    logprob: f32,
    /// 1-indexed rank across the full vocabulary (1 = highest probability).
    rank: u32,
    /// Top-K candidates sorted descending by logprob (ties broken by ascending token_id).
    /// Owned by the caller's allocator.
    top: []TopLogprob = &.{},

    pub fn deinit(self: *PromptLogprobPos, allocator: std.mem.Allocator) void {
        if (self.top.len > 0) allocator.free(self.top);
        self.top = &.{};
    }
};

pub const PromptLogprobsResult = struct {
    /// Length == `prompt_tokens.len`. Element 0 is always `null` (no preceding context).
    positions: []?PromptLogprobPos,
    /// Generated completion tokens following the prompt (empty when `max_tokens == 0`).
    completion_tokens: []u32 = &.{},
    /// Optional logprobs for each generated completion token (empty when unrequested).
    completion_logprobs: []?PromptLogprobPos = &.{},
    finish_reason: []const u8 = "stop",

    pub fn deinit(self: *PromptLogprobsResult, allocator: std.mem.Allocator) void {
        for (self.positions) |pos_opt| {
            if (pos_opt) |pos| {
                if (pos.top.len > 0) allocator.free(pos.top);
            }
        }
        if (self.positions.len > 0) allocator.free(self.positions);
        for (self.completion_logprobs) |pos_opt| {
            if (pos_opt) |pos| {
                if (pos.top.len > 0) allocator.free(pos.top);
            }
        }
        if (self.completion_logprobs.len > 0) allocator.free(self.completion_logprobs);
        if (self.completion_tokens.len > 0) allocator.free(self.completion_tokens);
        self.* = .{ .positions = &.{} };
    }
};

fn sanitizeFiniteLogit(raw: f32, softcap: f32) f64 {
    const s = sanitizeLogit(raw);
    const clamped: f32 = if (std.math.isPositiveInf(s))
        1.0e30
    else if (std.math.isNegativeInf(s))
        -1.0e30
    else
        s;
    return @as(f64, applySoftcap(clamped, softcap));
}

/// Computes numerically stable FP32 log-softmax statistics for `logits`:
/// the exact logprob and 1-indexed rank of `target_token_id`, plus the
/// top-`top_k` candidates sorted descending by logprob (ties broken by
/// ascending token_id). Always produces finite logprob values.
pub fn computeLogprobAndTopK(
    allocator: std.mem.Allocator,
    logits: []const f32,
    target_token_id: u32,
    top_k: u32,
    softcap: f32,
) !PromptLogprobPos {
    const n = logits.len;
    if (n == 0) return error.LengthMismatch;
    if (target_token_id >= n) return error.InvalidTokenId;

    const target_v = sanitizeFiniteLogit(logits[target_token_id], softcap);
    var max_v: f64 = -std.math.inf(f64);
    var chosen_rank: u32 = 1;
    for (logits, 0..) |raw, i| {
        const v = sanitizeFiniteLogit(raw, softcap);
        if (v > max_v) max_v = v;
        if (v > target_v or (v == target_v and @as(u32, @intCast(i)) < target_token_id)) {
            chosen_rank += 1;
        }
    }

    var sum_exp: f64 = 0.0;
    for (logits) |raw| {
        const v = sanitizeFiniteLogit(raw, softcap);
        sum_exp += @exp(v - max_v);
    }
    const log_denom = max_v + @log(if (sum_exp > 0.0) sum_exp else 1.0);
    const chosen_lp_f64 = target_v - log_denom;
    const chosen_lp: f32 = if (std.math.isFinite(chosen_lp_f64)) @floatCast(chosen_lp_f64) else -1.0e30;

    const k_lim: usize = @min(@as(usize, top_k), n);
    if (k_lim == 0) {
        return .{
            .token_id = target_token_id,
            .logprob = chosen_lp,
            .rank = chosen_rank,
            .top = &.{},
        };
    }

    const Cand = struct { v: f64, id: u32 };
    const heap_cmp = struct {
        // Returns true when `a` is strictly worse than `b` (smaller logit, or larger id on tie).
        fn worse(a: Cand, b: Cand) bool {
            return a.v < b.v or (a.v == b.v and a.id > b.id);
        }
        // Returns true when `a` ranks before `b` (larger logit, or smaller id on tie).
        fn better(_: void, a: Cand, b: Cand) bool {
            return a.v > b.v or (a.v == b.v and a.id < b.id);
        }
    };
    const top_cands = try allocator.alloc(Cand, k_lim);
    defer allocator.free(top_cands);

    // Maintain a bounded min-heap of size `k_lim` with the worst retained candidate at index 0.
    var m: usize = 0;
    for (logits, 0..) |raw, i| {
        const v = sanitizeFiniteLogit(raw, softcap);
        const cand = Cand{ .v = v, .id = @intCast(i) };
        if (m < k_lim) {
            var pos: usize = m;
            top_cands[pos] = cand;
            while (pos > 0) {
                const parent = (pos - 1) / 2;
                if (!heap_cmp.worse(top_cands[pos], top_cands[parent])) break;
                const tmp = top_cands[pos];
                top_cands[pos] = top_cands[parent];
                top_cands[parent] = tmp;
                pos = parent;
            }
            m += 1;
        } else {
            if (!heap_cmp.worse(top_cands[0], cand)) continue;
            top_cands[0] = cand;
            var pos: usize = 0;
            while (true) {
                const left = pos * 2 + 1;
                if (left >= m) break;
                const right = left + 1;
                const worst_child = if (right < m and heap_cmp.worse(top_cands[right], top_cands[left])) right else left;
                if (!heap_cmp.worse(top_cands[worst_child], top_cands[pos])) break;
                const tmp = top_cands[pos];
                top_cands[pos] = top_cands[worst_child];
                top_cands[worst_child] = tmp;
                pos = worst_child;
            }
        }
    }
    std.mem.sort(Cand, top_cands[0..m], {}, heap_cmp.better);

    const out = try allocator.alloc(TopLogprob, m);
    for (top_cands[0..m], 0..) |cd, j| {
        const lp_f64 = cd.v - log_denom;
        out[j] = .{
            .token_id = cd.id,
            .logprob = if (std.math.isFinite(lp_f64)) @floatCast(lp_f64) else -1.0e30,
            .rank = @intCast(j + 1),
        };
    }
    return .{
        .token_id = target_token_id,
        .logprob = chosen_lp,
        .rank = chosen_rank,
        .top = out,
    };
}

pub fn randU01FromSeed(seed: u64, step: u64) f32 {
    const z = common.splitmix64Mix(seed ^ (step *% common.SPLITMIX_GAMMA));
    const mant: u32 = @truncate((z >> 40) & 0x00FF_FFFF);
    const u = (@as(f32, @floatFromInt(mant)) + 0.5) / 16777216.0;
    return @min(0.9999999, @max(1.0e-7, u));
}

pub fn nextPrngU01(prng_state: *u64, seed: u64) f64 {
    var x = if (seed != 0) seed ^ prng_state.* else prng_state.*;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    prng_state.* = x *% 0x2545F4914F6CDD1D;
    return @as(f64, @floatFromInt(prng_state.* >> 11)) / @as(f64, 1 << 53);
}

pub inline fn applySoftcap(raw: f32, softcap: f32) f32 {
    if (!(softcap > 0.0)) return raw;
    return @floatCast(std.math.tanh(@as(f64, raw) / @as(f64, softcap)) * @as(f64, softcap));
}

pub inline fn sanitizeLogit(raw: f32) f32 {
    return if (std.math.isNan(raw)) -1.0e30 else raw;
}

const VEC_LEN: usize = 8;
const F32Vec = @Vector(VEC_LEN, f32);
const U32Vec = @Vector(VEC_LEN, u32);
const NEG_SAN: f32 = -1.0e30;

inline fn sanitizeVec(v: F32Vec) F32Vec {
    const neg: F32Vec = @splat(NEG_SAN);
    return @select(f32, v == v, v, neg);
}

inline fn rawMaxOnly(logits: []const f32) f32 {
    const n = logits.len;
    var max_v: f32 = NEG_SAN;
    var i: usize = 0;
    if (n >= VEC_LEN) {
        var vmax = sanitizeVec(logits[0..VEC_LEN].*);
        i = VEC_LEN;
        while (i + VEC_LEN <= n) : (i += VEC_LEN) {
            vmax = @max(vmax, sanitizeVec(logits[i..][0..VEC_LEN].*));
        }
        max_v = @max(max_v, @reduce(.Max, vmax));
    }
    while (i < n) : (i += 1) {
        const v = sanitizeLogit(logits[i]);
        if (v > max_v) max_v = v;
    }
    return max_v;
}

inline fn rawMinMax(logits: []const f32) struct { min_v: f32, max_v: f32 } {
    const n = logits.len;
    var min_v: f32 = 1.0e30;
    var max_v: f32 = NEG_SAN;
    var i: usize = 0;
    if (n >= VEC_LEN) {
        var vmin = sanitizeVec(logits[0..VEC_LEN].*);
        var vmax = vmin;
        i = VEC_LEN;
        while (i + VEC_LEN <= n) : (i += VEC_LEN) {
            const v = sanitizeVec(logits[i..][0..VEC_LEN].*);
            vmin = @min(vmin, v);
            vmax = @max(vmax, v);
        }
        min_v = @min(min_v, @reduce(.Min, vmin));
        max_v = @max(max_v, @reduce(.Max, vmax));
    }
    while (i < n) : (i += 1) {
        const v = sanitizeLogit(logits[i]);
        if (v < min_v) min_v = v;
        if (v > max_v) max_v = v;
    }
    return .{ .min_v = min_v, .max_v = max_v };
}

inline fn firstIndexEqual(logits: []const f32, target: f32) u32 {
    const n = logits.len;
    const tv: F32Vec = @splat(target);
    var i: usize = 0;
    while (i + VEC_LEN <= n) : (i += VEC_LEN) {
        const v = sanitizeVec(logits[i..][0..VEC_LEN].*);
        if (@reduce(.Or, v == tv)) {
            for (0..VEC_LEN) |lane| {
                if (sanitizeLogit(logits[i + lane]) == target) {
                    return @intCast(i + lane);
                }
            }
        }
    }
    while (i < n) : (i += 1) {
        if (sanitizeLogit(logits[i]) == target) return @intCast(i);
    }
    return 0;
}

pub fn argmaxRawLogits(logits: []const f32) struct { val: f32, idx: u32 } {
    if (logits.len == 0) return .{ .val = -std.math.inf(f32), .idx = 0 };
    const n = logits.len;
    var best_v: f32 = -std.math.inf(f32);
    var i: usize = 0;
    if (n >= VEC_LEN) {
        var vmax = sanitizeVec(logits[0..VEC_LEN].*);
        i = VEC_LEN;
        while (i + VEC_LEN <= n) : (i += VEC_LEN) {
            const v = sanitizeVec(logits[i..][0..VEC_LEN].*);
            vmax = @max(vmax, v);
        }
        best_v = @reduce(.Max, vmax);
    }
    while (i < n) : (i += 1) {
        const v = sanitizeLogit(logits[i]);
        if (v > best_v) best_v = v;
    }
    return .{ .val = best_v, .idx = firstIndexEqual(logits, best_v) };
}

inline fn rawThresholdForDelta(g_max_64: f64, delta_mul_t: f64, softcap: f32) ?f32 {
    const target_y: f64 = g_max_64 - delta_mul_t;
    var thr: f32 = undefined;
    if (softcap > 0.0) {
        const sc_64: f64 = softcap;
        if (target_y <= -sc_64) return -std.math.inf(f32);
        if (target_y >= sc_64) return null;
        const raw_est: f64 = sc_64 * std.math.atanh(target_y / sc_64);
        if (!std.math.isFinite(raw_est)) return -std.math.inf(f32);
        thr = @floatCast(raw_est);
        // Ensure applySoftcap(thr, softcap) <= target_y conservatively; fall back if
        // f32 softcap stays on a plateau (e.g. very small positive temperature).
        var guard: u32 = 0;
        while (guard < 4 and @as(f64, applySoftcap(thr, softcap)) > target_y) : (guard += 1) {
            thr = std.math.nextAfter(f32, thr, -std.math.inf(f32));
        }
        if (!std.math.isFinite(thr) or @as(f64, applySoftcap(thr, softcap)) > target_y) return null;
    } else {
        thr = @floatCast(target_y);
        if (@as(f64, thr) > target_y) {
            thr = std.math.nextAfter(f32, thr, -std.math.inf(f32));
        }
        if (@as(f64, thr) > target_y) return null;
    }
    return thr;
}

const PruneBandResult = struct {
    n0: usize,
    c1: u32,
    c2: u32,
    c3: u32,
    c4: u32,
};

// Compile-time conservative upper bounds for exp(-d) * (1 + 1e-12).
const PRUNE_D0: f64 = 14.0;
const PRUNE_D1: f64 = 18.0;
const PRUNE_D2: f64 = 22.0;
const PRUNE_D3: f64 = 28.0;
const PRUNE_W0_UB: f64 = 8.315287191035688e-7; // exp(-14) * (1 + 1e-12)
const PRUNE_W1_UB: f64 = 1.5229979744712645e-8; // exp(-18) * (1 + 1e-12)
const PRUNE_W2_UB: f64 = 2.7894680928689275e-10; // exp(-22) * (1 + 1e-12)
const PRUNE_W3_UB: f64 = 6.91440010694021e-13; // exp(-28) * (1 + 1e-12)

pub fn tryFastTopPSample(
    logits: []const f32,
    sp: SamplingParams,
    softcap: f32,
    u: f64,
    raw_max: f32,
    g_max_64: f64,
    inv_t: f64,
    exact_ref_bisect_gap: bool,
) ?u32 {
    if (!(raw_max > -1.0e29) or !std.math.isFinite(raw_max)) return null;
    const n = logits.len;
    const temp: f64 = sp.temperature;
    const t0 = rawThresholdForDelta(g_max_64, PRUNE_D0 * temp, softcap) orelse return null;
    const t1 = rawThresholdForDelta(g_max_64, PRUNE_D1 * temp, softcap) orelse return null;
    const t2 = rawThresholdForDelta(g_max_64, PRUNE_D2 * temp, softcap) orelse return null;
    const t3 = rawThresholdForDelta(g_max_64, PRUNE_D3 * temp, softcap) orelse return null;
    if (!std.math.isFinite(t0)) return null;

    const Cand = struct { v: f32, w: f64, i: u32 };
    var cands: [1024]Cand = undefined;
    var n0: usize = 0;

    const tv0: F32Vec = @splat(t0);
    const tv1: F32Vec = @splat(t1);
    const tv2: F32Vec = @splat(t2);
    const tv3: F32Vec = @splat(t3);
    var i: usize = 0;
    const ones: U32Vec = @splat(1);
    const zeros: U32Vec = @splat(0);
    var v_ge1: U32Vec = @splat(0);
    var v_ge2: U32Vec = @splat(0);
    var v_ge3: U32Vec = @splat(0);
    var c_ge1: u64 = 0;
    var c_ge2: u64 = 0;
    var c_ge3: u64 = 0;
    while (i + VEC_LEN <= n) : (i += VEC_LEN) {
        const v = sanitizeVec(logits[i..][0..VEC_LEN].*);
        if (@reduce(.Or, v >= tv0)) {
            inline for (0..VEC_LEN) |lane| {
                const rv = v[lane];
                if (rv >= t0) {
                    if (n0 >= 1024) return null;
                    cands[n0] = .{ .v = rv, .w = 0.0, .i = @intCast(i + lane) };
                    n0 += 1;
                }
            }
        }
        v_ge1 +%= @select(u32, v >= tv1, ones, zeros);
        v_ge2 +%= @select(u32, v >= tv2, ones, zeros);
        v_ge3 +%= @select(u32, v >= tv3, ones, zeros);
    }
    c_ge1 += @reduce(.Add, @as(@Vector(VEC_LEN, u64), v_ge1));
    c_ge2 += @reduce(.Add, @as(@Vector(VEC_LEN, u64), v_ge2));
    c_ge3 += @reduce(.Add, @as(@Vector(VEC_LEN, u64), v_ge3));
    while (i < n) : (i += 1) {
        const rv = sanitizeLogit(logits[i]);
        if (rv >= t0) {
            if (n0 >= 1024) return null;
            cands[n0] = .{ .v = rv, .w = 0.0, .i = @intCast(i) };
            n0 += 1;
        }
        if (rv >= t1) c_ge1 += 1;
        if (rv >= t2) c_ge2 += 1;
        if (rv >= t3) c_ge3 += 1;
    }
    if (n0 == 0) return null;

    const c1: f64 = @floatFromInt(c_ge1 -| n0);
    const c2: f64 = @floatFromInt(c_ge2 -| c_ge1);
    const c3: f64 = @floatFromInt(c_ge3 -| c_ge2);
    const c4: f64 = @floatFromInt(@as(u64, n) -| c_ge3);
    const tail_ub: f64 = c1 * PRUNE_W0_UB + c2 * PRUNE_W1_UB + c3 * PRUNE_W2_UB + c4 * PRUNE_W3_UB;

    var sum_c: f64 = 0.0;
    for (cands[0..n0]) |*cd| {
        const sv = applySoftcap(cd.v, softcap);
        cd.v = sv;
        const w = @exp((@as(f64, sv) - g_max_64) * inv_t);
        cd.w = w;
        sum_c += w;
    }
    if (!(sum_c > 0.0)) return null;

    std.mem.sort(Cand, cands[0..n0], {}, struct {
        fn lessThan(_: void, x: Cand, y: Cand) bool {
            return x.v > y.v or (x.v == y.v and x.i < y.i);
        }
    }.lessThan);

    const tp: f64 = sp.top_p;
    const tgt_lo: f64 = tp * sum_c;
    const tgt_hi: f64 = tp * (sum_c + tail_ub);
    var psum: f64 = 0.0;
    var p_end: usize = 0;
    var v_cut: f32 = cands[0].v;
    var found = false;
    while (p_end < n0) {
        const grp_v = cands[p_end].v;
        const psum_prev = psum;
        while (p_end < n0 and cands[p_end].v == grp_v) : (p_end += 1) {
            psum += cands[p_end].w;
        }
        if (psum >= tgt_lo) {
            if (psum < tgt_hi) return null;
            if (exact_ref_bisect_gap) {
                const g_max: f32 = @floatCast(g_max_64);
                const l_thr: f32 = if (softcap > 0.0) -softcap else g_max - 200.0 * @as(f32, @floatCast(temp));
                const gap_eps: f32 = @max(@as(f32, 0.0), g_max - l_thr) * 2.0e-7;
                const v_next: f32 = if (p_end < n0) cands[p_end].v else applySoftcap(t0, softcap);
                if (grp_v - v_next <= gap_eps) return null;
                // Because tot_k >= sum_c, tgt_lo <= tp * tot_k, so psum_prev < tgt_lo
                // already guarantees psum_prev < tp * tot_k strictly.
                if (psum_prev >= tgt_lo) return null;
            }
            v_cut = grp_v;
            found = true;
            break;
        }
    }
    if (!found) return null;
    if (p_end == 1) return cands[0].i;

    // Sort survivors by ascending index so tot_f and cdf match reference order bit-for-bit.
    std.mem.sort(Cand, cands[0..p_end], {}, struct {
        fn lessThan(_: void, x: Cand, y: Cand) bool {
            return x.i < y.i;
        }
    }.lessThan);
    var tot_f: f64 = 0.0;
    for (cands[0..p_end]) |cd| {
        if (cd.v >= v_cut) tot_f += cd.w;
    }
    if (!(tot_f > 0.0)) return cands[0].i;
    const tgt = u * tot_f;
    var cdf: f64 = 0.0;
    var picked = cands[0].i;
    for (cands[0..p_end]) |cd| {
        if (cd.v >= v_cut) {
            cdf += cd.w;
            picked = cd.i;
            if (cdf >= tgt) break;
        }
    }
    return picked;
}

inline fn floatToOrderedU32(f_in: f32) u32 {
    const f = if (f_in == 0.0) @as(f32, 0.0) else f_in;
    const u: u32 = @bitCast(f);
    return if ((u & 0x8000_0000) != 0) ~u else (u | 0x8000_0000);
}

inline fn orderedU32ToFloat(u: u32) f32 {
    const raw: u32 = if ((u & 0x8000_0000) != 0) (u & 0x7FFF_FFFF) else ~u;
    return @bitCast(raw);
}

fn radixSelectTopKRaw(logits: []const f32, top_k: u32) f32 {
    var rem_k = top_k;
    var prefix: u32 = 0;
    var thresh_u: u32 = 0;
    for (0..4) |pass| {
        const shift: u5 = @intCast((3 - pass) * 8);
        const mask: u32 = if (pass == 0) 0 else (~@as(u32, 0) << @intCast((4 - pass) * 8));
        var cnt: [256]u32 = @splat(0);
        for (logits) |raw| {
            const key = floatToOrderedU32(sanitizeLogit(raw));
            if ((key & mask) == prefix) {
                cnt[(key >> shift) & 0xFF] += 1;
            }
        }
        var acc: u32 = 0;
        var chosen: u32 = 0;
        var bkt: usize = 256;
        while (bkt > 0) {
            bkt -= 1;
            const c = cnt[bkt];
            if (acc + c >= rem_k) {
                chosen = @intCast(bkt);
                rem_k -= acc;
                break;
            }
            acc += c;
        }
        thresh_u = prefix | (chosen << shift);
        prefix = thresh_u;
    }
    return orderedU32ToFloat(thresh_u);
}

pub inline fn isGreedy(sp: SamplingParams) bool {
    return sp.temperature <= 0.0 or sp.top_k == 1;
}

pub fn sampleFromLogits(logits: []const f32, sp: SamplingParams, softcap: f32, rand_u: f64) u32 {
    const n = logits.len;
    if (n == 0) return 0;

    // Softcap tanh is strictly monotonic, so greedy argmax skips it completely.
    if (isGreedy(sp)) {
        return argmaxRawLogits(logits).idx;
    }

    const use_top_p = (sp.top_p > 0.0 and sp.top_p < 1.0);
    const inv_t: f64 = 1.0 / @as(f64, sp.temperature);
    const u: f64 = std.math.clamp(rand_u, @as(f64, 0.0), @as(f64, 0.99999994));

    // Ultra-fast provably exact SIMD pruned path for top_k == 0 and 0 < top_p < 1.
    if (sp.top_k == 0 and use_top_p and n >= 1024) {
        const fast_max = rawMaxOnly(logits);
        const fast_g_max_64: f64 = applySoftcap(fast_max, softcap);
        if (tryFastTopPSample(logits, sp, softcap, u, fast_max, fast_g_max_64, inv_t, true)) |picked| {
            return picked;
        }
    }

    const mm = rawMinMax(logits);
    const raw_min = mm.min_v;
    const raw_max = mm.max_v;
    const g_max_64: f64 = applySoftcap(raw_max, softcap);
    const argmax_i: u32 = firstIndexEqual(logits, raw_max);
    const raw_thr: f32 = if (sp.top_k > 0 and sp.top_k < n)
        radixSelectTopKRaw(logits, sp.top_k)
    else
        raw_min - 1.0;

    // Fast path for top_k <= 1024: exact descending sort + top-p + CDF (softcap only <= 1024 candidates).
    if (sp.top_k > 0 and sp.top_k <= 1024) {
        const Cand = struct { v: f64, i: u32 };
        var cands: [1024]Cand = undefined;
        var m_cand: usize = 0;
        const tv_k: F32Vec = @splat(raw_thr);
        var i: usize = 0;
        while (i + VEC_LEN <= n) : (i += VEC_LEN) {
            const vv = sanitizeVec(logits[i..][0..VEC_LEN].*);
            if (@reduce(.Or, vv >= tv_k)) {
                inline for (0..VEC_LEN) |lane| {
                    const rv = vv[lane];
                    if (rv >= raw_thr) {
                        if (m_cand < 1024) {
                            cands[m_cand] = .{ .v = @as(f64, rv), .i = @intCast(i + lane) };
                        }
                        m_cand += 1;
                    }
                }
            }
        }
        while (i < n) : (i += 1) {
            const v = sanitizeLogit(logits[i]);
            if (v >= raw_thr) {
                if (m_cand < 1024) {
                    cands[m_cand] = .{ .v = @as(f64, v), .i = @intCast(i) };
                }
                m_cand += 1;
            }
        }
        if (m_cand > 0 and m_cand <= 1024) {
            if (m_cand == 1) return cands[0].i;
            std.mem.sort(Cand, cands[0..m_cand], {}, struct {
                fn lessThan(_: void, x: Cand, y: Cand) bool {
                    return x.v > y.v or (x.v == y.v and x.i < y.i);
                }
            }.lessThan);
            const k_lim = @min(@as(usize, sp.top_k), m_cand);
            var tot_k: f64 = 0.0;
            for (cands[0..k_lim]) |*cd| {
                const sv: f64 = applySoftcap(@floatCast(cd.v), softcap);
                cd.v = @exp((sv - g_max_64) * inv_t);
                tot_k += cd.v;
            }
            var tot_f = tot_k;
            var p_end = k_lim;
            if (use_top_p and tot_k > 0.0) {
                const target = @as(f64, sp.top_p) * tot_k;
                var psum: f64 = 0.0;
                p_end = 0;
                while (p_end < k_lim) {
                    psum += cands[p_end].v;
                    p_end += 1;
                    if (psum >= target) break;
                }
                tot_f = psum;
            }
            if (!(tot_f > 0.0)) return cands[0].i;
            const tgt = u * tot_f;
            var cdf: f64 = 0.0;
            var picked = cands[0].i;
            for (cands[0..p_end]) |cd| {
                cdf += cd.v;
                picked = cd.i;
                if (cdf >= tgt) break;
            }
            return picked;
        }
    }

    const l_thr: f32 = applySoftcap(raw_thr, softcap);
    const g_max: f32 = @floatCast(g_max_64);

    // Pure temperature (no top_p) with top_k == 0 or top_k >= n: skip writing/reading 4 MiB cache.
    if (!use_top_p and (sp.top_k == 0 or sp.top_k >= n)) {
        var tot_all: f64 = 0.0;
        for (logits) |raw| {
            const rv = sanitizeLogit(raw);
            const v = applySoftcap(rv, softcap);
            tot_all += @exp((@as(f64, v) - g_max_64) * inv_t);
        }
        if (!(tot_all > 0.0)) return argmax_i;
        const tgt = u * tot_all;
        var cdf: f64 = 0.0;
        var picked = argmax_i;
        for (logits, 0..) |raw, i| {
            const rv = sanitizeLogit(raw);
            const v = applySoftcap(rv, softcap);
            cdf += @exp((@as(f64, v) - g_max_64) * inv_t);
            picked = @intCast(i);
            if (cdf >= tgt) break;
        }
        return picked;
    }

    const cc = slowCache(n) orelse return sampleSlowUncached(logits, sp, softcap, u, raw_thr, l_thr, g_max, g_max_64, inv_t, argmax_i);

    // One pass: every candidate's softcapped value and weight, in index order.
    var m: usize = 0;
    var tot_k: f64 = 0.0;
    if (sp.top_k == 0 or sp.top_k >= n) {
        for (logits, 0..) |raw, i| {
            const rv = sanitizeLogit(raw);
            const v = applySoftcap(rv, softcap);
            const w = @exp((@as(f64, v) - g_max_64) * inv_t);
            cc.idx[m] = @intCast(i);
            cc.v[m] = v;
            cc.w[m] = w;
            m += 1;
            tot_k += w;
        }
    } else {
        for (logits, 0..) |raw, i| {
            const rv = sanitizeLogit(raw);
            if (rv >= raw_thr) {
                const v = applySoftcap(rv, softcap);
                const w = @exp((@as(f64, v) - g_max_64) * inv_t);
                cc.idx[m] = @intCast(i);
                cc.v[m] = v;
                cc.w[m] = w;
                m += 1;
                tot_k += w;
            }
        }
    }
    var final_thr = l_thr;
    if (use_top_p and tot_k > 0.0) {
        var lo = l_thr;
        var hi = g_max;
        const target_sum: f64 = @as(f64, sp.top_p) * tot_k;
        var used_hist = false;
        // Order-preserving 256-bin histogram narrowing shrinks [lo, hi] by ~256x per pass
        // without permuting cc.v/cc.w/cc.idx or re-scanning logits.
        if (m > 512 and hi > lo and std.math.isFinite(hi - lo)) {
            var h_lo = lo;
            var h_hi = hi;
            var base_above: f64 = 0.0;
            var bsum: [256]f64 = undefined;
            var bmin: [256]f32 = undefined;
            var bmax: [256]f32 = undefined;
            var bcnt: [256]u32 = undefined;
            var it: u32 = 0;
            while (it < 5 and h_hi > h_lo) : (it += 1) {
                const span: f64 = @as(f64, h_hi) - @as(f64, h_lo);
                if (!(span > 0.0) or !std.math.isFinite(span)) break;
                const inv_span: f64 = 256.0 / span;
                bsum = @splat(0.0);
                bmin = @splat(std.math.inf(f32));
                bmax = @splat(-std.math.inf(f32));
                bcnt = @splat(0);
                for (cc.v[0..m], cc.w[0..m]) |v, w| {
                    if (v < h_lo or v > h_hi) continue;
                    const b_raw = (@as(f64, v) - @as(f64, h_lo)) * inv_span;
                    const b: usize = if (b_raw <= 0.0) 0 else if (b_raw >= 255.0) 255 else @intFromFloat(b_raw);
                    bsum[b] += w;
                    if (v < bmin[b]) bmin[b] = v;
                    if (v > bmax[b]) bmax[b] = v;
                    bcnt[b] += 1;
                }
                var acc = base_above;
                var wb: usize = 256;
                var found_wb = false;
                while (wb > 0) {
                    wb -= 1;
                    if (bcnt[wb] == 0) continue;
                    if (acc + bsum[wb] >= target_sum) {
                        found_wb = true;
                        break;
                    }
                    acc += bsum[wb];
                }
                if (!found_wb) break;
                base_above = acc;
                h_lo = bmin[wb];
                h_hi = bmax[wb];
                if (h_lo == h_hi or bcnt[wb] <= 64) break;
            }
            if (h_lo == h_hi) {
                final_thr = h_lo;
                used_hist = true;
            } else if (h_hi > h_lo) {
                // Refine within the tiny final [h_lo, h_hi] window over cc.v[0..m] (typically 0-64 hits).
                var rem_lo = h_lo;
                var rem_hi = h_hi;
                var sub_v: [1024]f32 = undefined;
                var sub_w: [1024]f64 = undefined;
                var sub_n: usize = 0;
                for (cc.v[0..m], cc.w[0..m]) |v, w| {
                    if (v >= h_lo and v <= h_hi) {
                        if (sub_n < sub_v.len) {
                            sub_v[sub_n] = v;
                            sub_w[sub_n] = w;
                            sub_n += 1;
                        } else {
                            sub_n = sub_v.len + 1;
                            break;
                        }
                    }
                }
                if (sub_n <= sub_v.len) {
                    for (0..24) |_| {
                        const mid = 0.5 * (rem_lo + rem_hi);
                        var psum: f64 = base_above;
                        for (sub_v[0..sub_n], sub_w[0..sub_n]) |v, w| {
                            if (v >= mid) psum += w;
                        }
                        if (psum >= target_sum) rem_lo = mid else rem_hi = mid;
                    }
                    final_thr = rem_lo;
                    used_hist = true;
                }
            }
        }
        if (!used_hist) {
            for (0..24) |_| {
                const mid = 0.5 * (lo + hi);
                var psum: f64 = 0.0;
                for (cc.v[0..m], cc.w[0..m]) |v, w| {
                    if (v >= mid) psum += w;
                }
                if (psum >= target_sum) {
                    lo = mid;
                    var j: usize = 0;
                    for (0..m) |k| {
                        if (cc.v[k] >= lo) {
                            cc.v[j] = cc.v[k];
                            cc.w[j] = cc.w[k];
                            cc.idx[j] = cc.idx[k];
                            j += 1;
                        }
                    }
                    m = j;
                } else hi = mid;
            }
            final_thr = lo;
        }
    }
    const cv = cc.v[0..m];
    const cw = cc.w[0..m];

    var tot_f: f64 = 0.0;
    for (cv, cw) |v, w| {
        if (v >= final_thr) tot_f += w;
    }
    if (!(tot_f > 0.0)) return argmax_i;

    const tgt = u * tot_f;
    var cdf: f64 = 0.0;
    var picked = argmax_i;
    for (cv, cw, cc.idx[0..m]) |v, w, i| {
        if (v >= final_thr) {
            cdf += w;
            picked = i;
            if (cdf >= tgt) break;
        }
    }
    return picked;
}

const SlowCache = struct { idx: []u32, v: []f32, w: []f64 };
threadlocal var tl_idx: []u32 = &.{};
threadlocal var tl_v: []f32 = &.{};
threadlocal var tl_w: []f64 = &.{};

/// Per-thread candidate buffers, grown to the largest vocabulary seen (16 B per entry).
fn slowCache(n: usize) ?SlowCache {
    if (tl_idx.len < n) {
        const a = std.heap.page_allocator;
        const idx = a.alloc(u32, n) catch return null;
        const v = a.alloc(f32, n) catch {
            a.free(idx);
            return null;
        };
        const w = a.alloc(f64, n) catch {
            a.free(idx);
            a.free(v);
            return null;
        };
        if (tl_idx.len > 0) {
            a.free(tl_idx);
            a.free(tl_v);
            a.free(tl_w);
        }
        tl_idx = idx;
        tl_v = v;
        tl_w = w;
    }
    return .{ .idx = tl_idx, .v = tl_v, .w = tl_w };
}

/// Fallback when the buffers cannot be allocated: the reference passes, unchanged.
fn sampleSlowUncached(logits: []const f32, sp: SamplingParams, softcap: f32, u: f64, raw_thr: f32, l_thr: f32, g_max: f32, g_max_64: f64, inv_t: f64, argmax_i: u32) u32 {
    var tot_k: f64 = 0.0;
    for (logits) |raw| {
        const rv = sanitizeLogit(raw);
        if (rv >= raw_thr) {
            const v = applySoftcap(rv, softcap);
            tot_k += @exp((@as(f64, v) - g_max_64) * inv_t);
        }
    }

    var final_thr = l_thr;
    if (sp.top_p > 0.0 and sp.top_p < 1.0 and tot_k > 0.0) {
        var lo = l_thr;
        var hi = g_max;
        const target_sum: f64 = @as(f64, sp.top_p) * tot_k;
        for (0..24) |_| {
            const mid = 0.5 * (lo + hi);
            var psum: f64 = 0.0;
            for (logits) |raw| {
                const rv = sanitizeLogit(raw);
                if (rv >= raw_thr) {
                    const v = applySoftcap(rv, softcap);
                    if (v >= mid) psum += @exp((@as(f64, v) - g_max_64) * inv_t);
                }
            }
            if (psum >= target_sum) lo = mid else hi = mid;
        }
        final_thr = lo;
    }

    var tot_f: f64 = 0.0;
    for (logits) |raw| {
        const rv = sanitizeLogit(raw);
        if (rv >= raw_thr) {
            const v = applySoftcap(rv, softcap);
            if (v >= final_thr) tot_f += @exp((@as(f64, v) - g_max_64) * inv_t);
        }
    }
    if (!(tot_f > 0.0)) return argmax_i;

    const tgt = u * tot_f;
    var cdf: f64 = 0.0;
    var picked = argmax_i;
    for (logits, 0..) |raw, i| {
        const rv = sanitizeLogit(raw);
        if (rv >= raw_thr) {
            const v = applySoftcap(rv, softcap);
            if (v >= final_thr) {
                cdf += @exp((@as(f64, v) - g_max_64) * inv_t);
                picked = @intCast(i);
                if (cdf >= tgt) break;
            }
        }
    }
    return picked;
}

/// The pre-cache implementation, kept as the exactness reference for tests and the bench.
pub fn sampleFromLogitsReference(logits: []const f32, sp: SamplingParams, softcap: f32, rand_u: f64) u32 {
    const n = logits.len;
    if (n == 0) return 0;

    // Softcap tanh is strictly monotonic, so greedy argmax skips it completely.
    if (isGreedy(sp)) {
        return argmaxRawLogits(logits).idx;
    }

    var raw_max: f32 = -1.0e30;
    var raw_min: f32 = 1.0e30;
    var argmax_i: u32 = 0;
    for (logits, 0..) |raw, i| {
        const v = sanitizeLogit(raw);
        if (v < raw_min) raw_min = v;
        const idx: u32 = @intCast(i);
        if (i == 0 or v > raw_max or (v == raw_max and idx < argmax_i)) {
            raw_max = v;
            argmax_i = idx;
        }
    }

    const raw_thr: f32 = if (sp.top_k > 0 and sp.top_k < n)
        radixSelectTopKRaw(logits, sp.top_k)
    else
        raw_min - 1.0;

    const g_max_64: f64 = applySoftcap(raw_max, softcap);
    const inv_t: f64 = 1.0 / @as(f64, sp.temperature);
    const u: f64 = std.math.clamp(rand_u, @as(f64, 0.0), @as(f64, 0.99999994));

    // Fast path for top_k <= 1024: exact descending sort + top-p + CDF (softcap only <= 1024 candidates).
    if (sp.top_k > 0 and sp.top_k <= 1024) {
        const Cand = struct { v: f64, i: u32 };
        var cands: [1024]Cand = undefined;
        var m_cand: usize = 0;
        for (logits, 0..) |raw, i| {
            const v = sanitizeLogit(raw);
            if (v >= raw_thr) {
                if (m_cand < 1024) {
                    cands[m_cand] = .{ .v = @as(f64, v), .i = @intCast(i) };
                }
                m_cand += 1;
            }
        }
        if (m_cand > 0 and m_cand <= 1024) {
            if (m_cand == 1) return cands[0].i;
            std.mem.sort(Cand, cands[0..m_cand], {}, struct {
                fn lessThan(_: void, x: Cand, y: Cand) bool {
                    return x.v > y.v or (x.v == y.v and x.i < y.i);
                }
            }.lessThan);
            const k_lim = @min(@as(usize, sp.top_k), m_cand);
            var tot_k: f64 = 0.0;
            for (cands[0..k_lim]) |*cd| {
                const sv: f64 = applySoftcap(@floatCast(cd.v), softcap);
                cd.v = @exp((sv - g_max_64) * inv_t);
                tot_k += cd.v;
            }
            var tot_f = tot_k;
            var p_end = k_lim;
            if (sp.top_p > 0.0 and sp.top_p < 1.0 and tot_k > 0.0) {
                const target = @as(f64, sp.top_p) * tot_k;
                var psum: f64 = 0.0;
                p_end = 0;
                while (p_end < k_lim) {
                    psum += cands[p_end].v;
                    p_end += 1;
                    if (psum >= target) break;
                }
                tot_f = psum;
            }
            if (!(tot_f > 0.0)) return cands[0].i;
            const tgt = u * tot_f;
            var cdf: f64 = 0.0;
            var picked = cands[0].i;
            for (cands[0..p_end]) |cd| {
                cdf += cd.v;
                picked = cd.i;
                if (cdf >= tgt) break;
            }
            return picked;
        }
    }

    const l_thr: f32 = applySoftcap(raw_thr, softcap);
    const g_max: f32 = @floatCast(g_max_64);
    var tot_k: f64 = 0.0;
    for (logits) |raw| {
        const rv = sanitizeLogit(raw);
        if (rv >= raw_thr) {
            const v = applySoftcap(rv, softcap);
            tot_k += @exp((@as(f64, v) - g_max_64) * inv_t);
        }
    }

    var final_thr = l_thr;
    if (sp.top_p > 0.0 and sp.top_p < 1.0 and tot_k > 0.0) {
        var lo = l_thr;
        var hi = g_max;
        const target_sum: f64 = @as(f64, sp.top_p) * tot_k;
        for (0..24) |_| {
            const mid = 0.5 * (lo + hi);
            var psum: f64 = 0.0;
            for (logits) |raw| {
                const rv = sanitizeLogit(raw);
                if (rv >= raw_thr) {
                    const v = applySoftcap(rv, softcap);
                    if (v >= mid) psum += @exp((@as(f64, v) - g_max_64) * inv_t);
                }
            }
            if (psum >= target_sum) lo = mid else hi = mid;
        }
        final_thr = lo;
    }

    var tot_f: f64 = 0.0;
    for (logits) |raw| {
        const rv = sanitizeLogit(raw);
        if (rv >= raw_thr) {
            const v = applySoftcap(rv, softcap);
            if (v >= final_thr) tot_f += @exp((@as(f64, v) - g_max_64) * inv_t);
        }
    }
    if (!(tot_f > 0.0)) return argmax_i;

    const tgt = u * tot_f;
    var cdf: f64 = 0.0;
    var picked = argmax_i;
    for (logits, 0..) |raw, i| {
        const rv = sanitizeLogit(raw);
        if (rv >= raw_thr) {
            const v = applySoftcap(rv, softcap);
            if (v >= final_thr) {
                cdf += @exp((@as(f64, v) - g_max_64) * inv_t);
                picked = @intCast(i);
                if (cdf >= tgt) break;
            }
        }
    }
    return picked;
}

test "greedy argmax and softcap sampling basics" {
    const logits = [_]f32{ 1.0, 4.0, 2.5, -1.0 };
    try std.testing.expectEqual(@as(u32, 1), sampleFromLogits(&logits, .{}, 30.0, 0.5));
    try std.testing.expectEqual(@as(u32, 1), sampleFromLogits(&logits, .{ .temperature = 0.8, .top_k = 1 }, 30.0, 0.25));
    try std.testing.expect(isGreedy(.{ .temperature = 0.0, .top_k = 40, .top_p = 0.9 }));
    try std.testing.expect(isGreedy(.{ .temperature = 0.8, .top_k = 1, .top_p = 0.9 }));
    try std.testing.expect(!isGreedy(.{ .temperature = 0.7, .top_k = 0, .top_p = 0.9 }));

    const ties = [_]f32{ std.math.nan(f32), 4.0, 2.5, 4.0, -2.0, 0.0, 3.0, 2.0 };
    try std.testing.expectEqual(@as(u32, 1), sampleFromLogits(&ties, .{}, 10.0, 0.5));
    const tok_k = sampleFromLogits(&ties, .{ .temperature = 0.8, .top_k = 3, .top_p = 0.9 }, 10.0, 0.1);
    try std.testing.expect(tok_k == 1 or tok_k == 3 or tok_k == 6);
    const tok_p = sampleFromLogits(&ties, .{ .temperature = 0.7, .top_k = 0, .top_p = 0.8 }, 10.0, 0.2);
    try std.testing.expect(tok_p == 1 or tok_p == 3 or tok_p == 6);

    // Regression: softcap plateau at tiny temperature must fall back instead of dropping tied plateau tokens.
    var plateau: [1024]f32 = @splat(-50.0);
    plateau[10] = 300.0;
    plateau[20] = 300.1;
    plateau[30] = 300.2;
    const sp_tiny = SamplingParams{ .temperature = 1.0e-8, .top_k = 0, .top_p = 0.95 };
    const max_p = applySoftcap(300.2, 30.0);
    try std.testing.expectEqual(max_p, applySoftcap(300.0, 30.0));
    try std.testing.expectEqual(@as(?u32, null), tryFastTopPSample(&plateau, sp_tiny, 30.0, 0.5, 300.2, max_p, 1.0e8, false));
    try std.testing.expectEqual(
        sampleFromLogitsReference(&plateau, sp_tiny, 30.0, 0.1),
        sampleFromLogits(&plateau, sp_tiny, 30.0, 0.1),
    );
    try std.testing.expectEqual(
        sampleFromLogitsReference(&plateau, sp_tiny, 30.0, 0.5),
        sampleFromLogits(&plateau, sp_tiny, 30.0, 0.5),
    );
    try std.testing.expectEqual(
        sampleFromLogitsReference(&plateau, sp_tiny, 30.0, 0.9),
        sampleFromLogits(&plateau, sp_tiny, 30.0, 0.9),
    );
}

test "cached slow-path sampler picks exactly the reference token" {
    var prng = std.Random.DefaultPrng.init(0x5eed_0c0de);
    const r = prng.random();
    const n_max: usize = 40_000;
    const logits = try std.testing.allocator.alloc(f32, n_max);
    defer std.testing.allocator.free(logits);
    const temps = [_]f32{ 0.3, 0.7, 1.0, 1.5 };
    const top_ps = [_]f32{ 0.5, 0.9, 0.95, 1.0, 0.0 };
    const softcaps = [_]f32{ 0.0, 30.0 };
    const top_ks = [_]u32{ 0, 2000, 50 };
    var trials: usize = 0;
    var diff_seen = false;
    for (0..60) |round| {
        const n = 1000 + r.uintLessThan(usize, n_max - 1000);
        const lg = logits[0..n];
        const scale = 1.0 + r.float(f32) * 12.0;
        for (lg) |*x| x.* = (r.float(f32) * 2.0 - 1.0) * scale;
        if (round % 5 == 0) for (lg[0 .. n / 4]) |*x| {
            x.* = lg[0]; // many exact ties
        };
        const has_nan = (round % 7 == 0);
        const nan_idx: ?usize = if (has_nan) blk_nan: {
            const ni = r.uintLessThan(usize, n);
            lg[ni] = std.math.nan(f32);
            break :blk_nan ni;
        } else null;
        if (round % 11 == 0) lg[r.uintLessThan(usize, n)] = scale * 4.0; // one dominant token
        for (temps) |t| for (top_ps) |tp| for (softcaps) |sc| for (top_ks) |tk| {
            for (0..4) |step| {
                const sp = SamplingParams{ .temperature = t, .top_p = tp, .top_k = tk, .seed = round };
                const u: f64 = randU01FromSeed(round *% 7919 +% 1, step);
                const a = sampleFromLogits(lg, sp, sc, u);
                const b = sampleFromLogitsReference(lg, sp, sc, u);
                if (nan_idx) |ni| {
                    try std.testing.expect(a != @as(u32, @intCast(ni)));
                    // The pre-change reference bisection stalls at ~-5.96e22 when raw_min == -1e30
                    // (from sanitized NaN) and top_k == 0, disabling top_p; verify exact equality
                    // on all cases where raw_thr is finite and non-sentinel.
                    if (tk > 0 or tp <= 0.0 or tp >= 1.0) {
                        try std.testing.expectEqual(b, a);
                    }
                } else {
                    try std.testing.expectEqual(b, a);
                }
                if (a != argmaxRawLogits(lg).idx) diff_seen = true;
                trials += 1;
            }
        };
    }
    try std.testing.expect(trials > 10_000);
    try std.testing.expect(diff_seen); // the test really samples, not only argmax
}

test "computeLogprobAndTopK computes exact log-softmax, ranks, ties, softcap, and target outside top-k" {
    const logits = [_]f32{ 0.0, 2.0, 1.0, 2.0, -5.0, std.math.nan(f32) };
    // Target 4 is outside top-2; tied max at indices 1 and 3 (1 wins tiebreak => rank 1, 3 => rank 2).
    var res = try computeLogprobAndTopK(std.testing.allocator, &logits, 4, 2, 0.0);
    defer res.deinit(std.testing.allocator);

    try std.testing.expectEqual(@as(u32, 4), res.token_id);
    try std.testing.expectEqual(@as(u32, 5), res.rank);
    try std.testing.expect(std.math.isFinite(res.logprob));
    try std.testing.expectEqual(@as(usize, 2), res.top.len);
    try std.testing.expectEqual(@as(u32, 1), res.top[0].token_id);
    try std.testing.expectEqual(@as(u32, 1), res.top[0].rank);
    try std.testing.expectEqual(@as(u32, 3), res.top[1].token_id);
    try std.testing.expectEqual(@as(u32, 2), res.top[1].rank);
    try std.testing.expectApproxEqAbs(res.top[0].logprob, res.top[1].logprob, 1e-6);

    const denom = @exp(0.0) + @exp(2.0) + @exp(1.0) + @exp(2.0) + @exp(-5.0) + @exp(-1.0e30);
    try std.testing.expectApproxEqAbs(@as(f32, @floatCast(-5.0 - @log(denom))), res.logprob, 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, @floatCast(2.0 - @log(denom))), res.top[0].logprob, 1e-5);

    // top_k = 0 returns empty slice
    var r0 = try computeLogprobAndTopK(std.testing.allocator, &logits, 1, 0, 0.0);
    defer r0.deinit(std.testing.allocator);
    try std.testing.expectEqual(@as(usize, 0), r0.top.len);
    try std.testing.expectEqual(@as(u32, 1), r0.rank);

    // softcap matches monotonic transform
    var rsc = try computeLogprobAndTopK(std.testing.allocator, &logits, 1, 3, 2.0);
    defer rsc.deinit(std.testing.allocator);
    try std.testing.expectEqual(@as(u32, 1), rsc.rank);
    try std.testing.expect(std.math.isFinite(rsc.logprob));
    try std.testing.expectEqual(@as(usize, 3), rsc.top.len);
}

test "sampler bench: cached vs reference (prints timing)" {
    var prng = std.Random.DefaultPrng.init(42);
    const r = prng.random();
    const n: usize = 248_320;
    const logits = try std.testing.allocator.alloc(f32, n);
    defer std.testing.allocator.free(logits);
    for (logits) |*x| x.* = (r.float(f32) * 2.0 - 1.0) * 8.0 + @as(f32, if (r.uintLessThan(u32, 1000) == 0) 10.0 else 0.0);
    const iters: usize = 20;
    const peaked = try std.testing.allocator.alloc(f32, n);
    defer std.testing.allocator.free(peaked);
    // LLM-like: a few strong tokens, a long low tail.
    for (peaked, 0..) |*x, i| x.* = if (i % 9973 == 0) 18.0 + r.float(f32) * 4.0 else r.floatNorm(f32) * 2.0;
    for ([_][]const f32{ logits, peaked }, 0..) |lg_set, which| for ([_]f32{ 0.0, 30.0 }) |sc| {
        const lg = lg_set;
        const sp = SamplingParams{ .temperature = 0.7, .top_p = 0.95, .top_k = 0 };
        const t0 = common.nowNs();
        var acc: u64 = 0;
        for (0..iters) |i| acc +%= sampleFromLogitsReference(lg, sp, sc, randU01FromSeed(1, i));
        const t1 = common.nowNs();
        var acc2: u64 = 0;
        for (0..iters) |i| acc2 +%= sampleFromLogits(lg, sp, sc, randU01FromSeed(1, i));
        const t2 = common.nowNs();
        const ref_ns: u64 = @intCast(t1 - t0);
        const new_ns: u64 = @intCast(t2 - t1);
        try std.testing.expectEqual(acc, acc2);
        std.debug.print("[sampler-bench] {s} vocab={d} softcap={d} T=0.7 top_p=0.95: reference {d:.2} ms/token, cached {d:.2} ms/token\n", .{
            if (which == 0) "uniform" else "peaked", n, sc, @as(f64, @floatFromInt(ref_ns)) / 1e6 / iters, @as(f64, @floatFromInt(new_ns)) / 1e6 / iters,
        });
    };
}

test "sampling and logprob edge cases: odd SIMD tails, NaN, +/-inf, all-equal ties" {
    const inf = std.math.inf(f32);
    const nan = std.math.nan(f32);

    // Non-multiple-of-8 lengths exercise SIMD scalar tail masks cleanly.
    const odd_lens = [_]usize{ 1, 3, 7, 13, 1025, 1031 };
    const alloc = std.testing.allocator;
    for (odd_lens) |len| {
        const lg = try alloc.alloc(f32, len);
        defer alloc.free(lg);

        // Case 1: all NaN => greedy returns index 0; stochastic sanitizes all to -1e30 (in-bounds, finite logprobs).
        @memset(lg, nan);
        try std.testing.expectEqual(@as(u32, 0), sampleFromLogits(lg, .{}, 0.0, 0.5));
        try std.testing.expect(sampleFromLogits(lg, .{ .temperature = 0.8, .top_k = 0, .top_p = 0.9 }, 0.0, 0.5) < @as(u32, @intCast(len)));
        try std.testing.expect(sampleFromLogits(lg, .{ .temperature = 0.8, .top_k = 4, .top_p = 0.9 }, 30.0, 0.5) < @as(u32, @intCast(len)));
        var lp_nan = try computeLogprobAndTopK(alloc, lg, 0, 3, 0.0);
        defer lp_nan.deinit(alloc);
        try std.testing.expect(std.math.isFinite(lp_nan.logprob));
        try std.testing.expectEqual(@as(u32, 1), lp_nan.rank);

        // Case 2: all -inf => deterministic index 0, finite logprobs.
        @memset(lg, -inf);
        try std.testing.expectEqual(@as(u32, 0), sampleFromLogits(lg, .{ .temperature = 0.7, .top_p = 0.95 }, 0.0, 0.3));
        var lp_ninf = try computeLogprobAndTopK(alloc, lg, @intCast(len - 1), 2, 0.0);
        defer lp_ninf.deinit(alloc);
        try std.testing.expect(std.math.isFinite(lp_ninf.logprob));

        // Case 3: dominant +inf at the final tail element.
        @memset(lg, -1.0);
        lg[len - 1] = inf;
        try std.testing.expectEqual(@as(u32, @intCast(len - 1)), sampleFromLogits(lg, .{}, 0.0, 0.5));
        try std.testing.expectEqual(@as(u32, @intCast(len - 1)), sampleFromLogits(lg, .{ .temperature = 0.9, .top_k = 0, .top_p = 0.9 }, 0.0, 0.5));
        try std.testing.expectEqual(@as(u32, @intCast(len - 1)), sampleFromLogits(lg, .{ .temperature = 0.9, .top_k = 3, .top_p = 0.9 }, 0.0, 0.5));
        var lp_pinf = try computeLogprobAndTopK(alloc, lg, @intCast(len - 1), 2, 0.0);
        defer lp_pinf.deinit(alloc);
        try std.testing.expect(std.math.isFinite(lp_pinf.logprob));
        try std.testing.expectEqual(@as(u32, 1), lp_pinf.rank);

        // Case 4: exact all-equal tie breaks to lowest index for greedy.
        @memset(lg, 1.25);
        try std.testing.expectEqual(@as(u32, 0), sampleFromLogits(lg, .{}, 0.0, 0.99));
        try std.testing.expectEqual(@as(u32, 0), sampleFromLogits(lg, .{ .temperature = 0.0, .top_k = 5 }, 30.0, 0.99));
    }
}
