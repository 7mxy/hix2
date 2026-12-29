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

pub fn argmaxRawLogits(logits: []const f32) struct { val: f32, idx: u32 } {
    var best_v: f32 = -std.math.inf(f32);
    var best_i: u32 = 0;
    var found = false;
    for (logits, 0..) |raw, i| {
        const v = sanitizeLogit(raw);
        const idx: u32 = @intCast(i);
        if (!found or v > best_v or (v == best_v and idx < best_i)) {
            best_v = v;
            best_i = idx;
            found = true;
        }
    }
    return .{ .val = best_v, .idx = best_i };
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
    const cc = slowCache(n) orelse return sampleSlowUncached(logits, sp, softcap, u, raw_thr, l_thr, g_max, g_max_64, inv_t, argmax_i);

    // One pass: every candidate's softcapped value and weight, in index order. The passes
    // below add exactly these f64 values in the same order as the reference, so the sums,
    // the threshold and the pick are bit-identical; they just skip tanh/exp and non-candidates.
    var m: usize = 0;
    var tot_k: f64 = 0.0;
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
    var final_thr = l_thr;
    if (sp.top_p > 0.0 and sp.top_p < 1.0 and tot_k > 0.0) {
        var lo = l_thr;
        var hi = g_max;
        const target_sum: f64 = @as(f64, sp.top_p) * tot_k;
        for (0..24) |_| {
            const mid = 0.5 * (lo + hi);
            var psum: f64 = 0.0;
            for (cc.v[0..m], cc.w[0..m]) |v, w| {
                if (v >= mid) psum += w;
            }
            if (psum >= target_sum) {
                lo = mid;
                // Entries below lo can never pass a later mid (mid >= lo) or the final
                // threshold (= lo), so drop them, keeping index order: same sums.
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
        if (round % 7 == 0) lg[r.uintLessThan(usize, n)] = std.math.nan(f32);
        if (round % 11 == 0) lg[r.uintLessThan(usize, n)] = scale * 4.0; // one dominant token
        for (temps) |t| for (top_ps) |tp| for (softcaps) |sc| for (top_ks) |tk| {
            for (0..4) |step| {
                const sp = SamplingParams{ .temperature = t, .top_p = tp, .top_k = tk, .seed = round };
                const u: f64 = randU01FromSeed(round *% 7919 +% 1, step);
                const a = sampleFromLogits(lg, sp, sc, u);
                const b = sampleFromLogitsReference(lg, sp, sc, u);
                try std.testing.expectEqual(b, a);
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
