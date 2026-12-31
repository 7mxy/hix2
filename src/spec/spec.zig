const std = @import("std");
const util = @import("util");

pub const suffix_recycle = @import("suffix_recycle.zig");
pub const litetree = @import("litetree.zig");
pub const solospec_core = @import("solospec_core.zig");
pub const driver = @import("driver.zig");
pub const adaptive_cost = @import("adaptive_cost.zig");

test {
    _ = adaptive_cost;
}
pub const SuffixSpecMode = suffix_recycle.SuffixSpecMode;
pub const LiteTreeMode = litetree.LiteTreeMode;
pub const SoloSpecBlockMode = litetree.SoloSpecBlockMode;
pub const parseSuffixSpecMode = suffix_recycle.parseSuffixSpecMode;
pub const suffixSpecModeName = suffix_recycle.suffixSpecModeName;
pub const parseLiteTreeMode = litetree.parseLiteTreeMode;
pub const liteTreeModeName = litetree.liteTreeModeName;
pub const parseSoloSpecBlockMode = litetree.parseSoloSpecBlockMode;
pub const soloSpecBlockModeName = litetree.soloSpecBlockModeName;

/// Speculative decoding backend selection across architectures.
pub const SpeculatorMode = enum {
    auto,
    none,
    mtp,
    dflash2,
    dspark,
    solospec,
    dspine,
    dspine2,
};

pub fn parseSpeculatorMode(raw: []const u8) !SpeculatorMode {
    if (std.mem.eql(u8, raw, "auto")) return .auto;
    if (std.mem.eql(u8, raw, "none") or std.mem.eql(u8, raw, "off")) return .none;
    if (std.mem.eql(u8, raw, "mtp")) return .mtp;
    if (std.mem.eql(u8, raw, "dflash2")) return .dflash2;
    if (std.mem.eql(u8, raw, "dspark")) return .dspark;
    if (std.mem.eql(u8, raw, "solospec")) return .solospec;
    if (std.mem.eql(u8, raw, "dspine")) return .dspine;
    if (std.mem.eql(u8, raw, "dspine2")) return .dspine2;
    return error.InvalidArgument;
}

pub fn speculatorModeName(mode: SpeculatorMode) []const u8 {
    return switch (mode) {
        .auto => "auto",
        .none => "none",
        .mtp => "mtp",
        .dflash2 => "dflash2",
        .dspark => "dspark",
        .solospec => "solospec",
        .dspine => "dspine",
        .dspine2 => "dspine2",
    };
}

/// MTP multi-step speculative draft depth selection (`auto` uses concurrency-adaptive K).
pub const MtpStepsMode = enum(u8) {
    auto = 0,
    k1 = 1,
    k2 = 2,
    k3 = 3,
    k4 = 4,
    k5 = 5,
};

pub fn parseMtpStepsMode(raw: []const u8) !MtpStepsMode {
    if (std.ascii.eqlIgnoreCase(raw, "auto")) return .auto;
    if (std.mem.eql(u8, raw, "1")) return .k1;
    if (std.mem.eql(u8, raw, "2")) return .k2;
    if (std.mem.eql(u8, raw, "3")) return .k3;
    return error.InvalidArgument;
}

pub const VerifyResult = struct {
    n_accepted: usize,
    bonus_or_fix_tok: u32,
};

pub const StochasticVerifyResult = VerifyResult;

pub const argmaxF32 = util.common.argmaxF32;

pub fn verifyGreedy(
    draft_tokens: []const u32,
    target_logits_rows: []const f32,
    vocab_size: usize,
) VerifyResult {
    const k = draft_tokens.len;
    std.debug.assert(target_logits_rows.len == (k + 1) * vocab_size);
    for (0..k) |i| {
        const pred = argmaxF32(target_logits_rows[i * vocab_size ..][0..vocab_size]);
        if (pred != draft_tokens[i]) {
            return .{ .n_accepted = i, .bonus_or_fix_tok = pred };
        }
    }
    const bonus = argmaxF32(target_logits_rows[k * vocab_size ..][0..vocab_size]);
    return .{ .n_accepted = k, .bonus_or_fix_tok = bonus };
}

fn nextRandU01(state: *u64) f64 {
    return util.sampling.nextPrngU01(state, 0);
}

pub fn softmaxTempF64(logits: []const f32, temp: f64, probs: []f64) void {
    const n = logits.len;
    if (n == 0) return;
    if (!std.math.isFinite(temp) or temp <= 0.0) {
        var best_v: f32 = -std.math.inf(f32);
        var best_i: usize = 0;
        for (logits, 0..) |v, i| {
            const sv: f32 = if (std.math.isNan(v)) -std.math.inf(f32) else v;
            if (i == 0 or sv > best_v) {
                best_v = sv;
                best_i = i;
            }
        }
        @memset(probs, 0.0);
        probs[best_i] = 1.0;
        return;
    }
    var mx: f64 = -std.math.inf(f64);
    for (logits) |v| {
        const fv: f64 = if (std.math.isNan(v)) -std.math.inf(f64) else @as(f64, v) / temp;
        if (fv > mx) mx = fv;
    }
    if (std.math.isPositiveInf(mx)) {
        var n_inf: usize = 0;
        for (logits) |v| {
            if (!std.math.isNan(v) and std.math.isPositiveInf(@as(f64, v) / temp)) n_inf += 1;
        }
        const w: f64 = if (n_inf > 0) 1.0 / @as(f64, @floatFromInt(n_inf)) else 0.0;
        for (logits, 0..) |v, i| {
            probs[i] = if (!std.math.isNan(v) and std.math.isPositiveInf(@as(f64, v) / temp)) w else 0.0;
        }
        if (n_inf == 0) probs[0] = 1.0;
        return;
    }
    if (!std.math.isFinite(mx)) {
        @memset(probs, 0.0);
        probs[0] = 1.0;
        return;
    }
    var sum: f64 = 0.0;
    for (logits, 0..) |v, i| {
        const fv: f64 = if (std.math.isNan(v)) -std.math.inf(f64) else @as(f64, v) / temp;
        const e = @exp(fv - mx);
        probs[i] = e;
        sum += e;
    }
    if (!(sum > 0.0) or !std.math.isFinite(sum)) {
        @memset(probs, 0.0);
        probs[0] = 1.0;
        return;
    }
    const inv = 1.0 / sum;
    for (probs) |*p| p.* *= inv;
}

pub fn sampleCategorical(probs: []const f64, rng_state: *u64) u32 {
    if (probs.len == 0) return 0;
    const u = nextRandU01(rng_state);
    var cum: f64 = 0.0;
    var last_pos: usize = 0;
    var seen_pos = false;
    for (probs, 0..) |p, i| {
        if (!(p > 0.0) or !std.math.isFinite(p)) continue;
        last_pos = i;
        seen_pos = true;
        cum += p;
        if (u < cum) return @intCast(i);
    }
    return if (seen_pos) @intCast(last_pos) else 0;
}

inline fn nonNegF64ToU64(p: f64) u64 {
    return if (p > 0.0) @bitCast(p) else 0;
}

inline fn u64ToNonNegF64(u: u64) f64 {
    return @bitCast(u);
}

/// Exact MSB radix-256 selection of the `k`-th largest non-negative `f64` value in `probs`.
fn radixSelectTopKNonNegF64(probs: []const f64, k: usize) f64 {
    var rem_k = k;
    var prefix: u64 = 0;
    var max_u: u64 = 0;
    for (probs) |p| {
        const u = nonNegF64ToU64(p);
        if (u > max_u) max_u = u;
    }
    if (max_u == 0) return 0.0;
    var pass: usize = 0;
    while (pass < 8) : (pass += 1) {
        const shift: u6 = @intCast((7 - pass) * 8);
        const mask: u64 = if (pass == 0) 0 else (~@as(u64, 0) << @intCast((8 - pass) * 8));
        var cnt: [256]usize = @splat(0);
        for (probs) |p| {
            const u = nonNegF64ToU64(p);
            if ((u & mask) == prefix) {
                cnt[@intCast((u >> shift) & 0xFF)] += 1;
            }
        }
        var acc: usize = 0;
        var chosen: u64 = 0;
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
        prefix |= chosen << shift;
    }
    return u64ToNonNegF64(prefix);
}

/// Exact MSB radix-256 cutoff for `top_p`: returns the largest `p_cut >= min_p` such that
/// `sum_{p >= p_cut} p >= target_p` (with ties at `p_cut` all included).
fn radixCutoffTopPNonNegF64(probs: []const f64, min_p: f64, target_p: f64) f64 {
    var prefix: u64 = 0;
    var above_sum: f64 = 0.0;
    var pass: usize = 0;
    while (pass < 8) : (pass += 1) {
        const shift: u6 = @intCast((7 - pass) * 8);
        const mask: u64 = if (pass == 0) 0 else (~@as(u64, 0) << @intCast((8 - pass) * 8));
        var bsum: [256]f64 = @splat(0.0);
        var bcnt: [256]usize = @splat(0);
        for (probs) |p| {
            if (p < min_p) continue;
            const u = nonNegF64ToU64(p);
            if ((u & mask) == prefix) {
                const b: usize = @intCast((u >> shift) & 0xFF);
                bsum[b] += p;
                bcnt[b] += 1;
            }
        }
        var acc: f64 = above_sum;
        var chosen: u64 = 0;
        var bkt: usize = 256;
        while (bkt > 0) {
            bkt -= 1;
            if (bcnt[bkt] == 0) continue;
            if (acc + bsum[bkt] >= target_p) {
                chosen = @intCast(bkt);
                break;
            }
            acc += bsum[bkt];
        }
        above_sum = acc;
        prefix |= chosen << shift;
    }
    return @max(min_p, u64ToNonNegF64(prefix));
}

pub fn applyTopKTopP(probs: []f64, top_k: u32, top_p: f64, tmp_idx: []usize) void {
    const V = probs.len;
    if (V == 0) return;
    const use_top_p = (top_p > 0.0 and top_p < 1.0);
    if ((top_k == 0 or top_k >= V) and !use_top_p) return;

    const k_lim: usize = if (top_k > 0 and top_k < V) @intCast(top_k) else V;

    // Small-vocabulary fast path (e.g. sparse candidate lists of <= 512 elements).
    if (V <= 512) {
        for (0..V) |i| tmp_idx[i] = i;
        const Ctx = struct { p: []const f64 };
        std.mem.sort(usize, tmp_idx[0..V], Ctx{ .p = probs }, struct {
            fn lessThan(ctx: Ctx, a: usize, b: usize) bool {
                return ctx.p[a] > ctx.p[b] or (ctx.p[a] == ctx.p[b] and a < b);
            }
        }.lessThan);
        var tot_k: f64 = 0.0;
        for (0..k_lim) |i| tot_k += probs[tmp_idx[i]];
        const target_p = top_p * tot_k;
        var keep: usize = 0;
        var cum: f64 = 0.0;
        while (keep < k_lim) {
            cum += probs[tmp_idx[keep]];
            keep += 1;
            if (use_top_p and cum >= target_p) {
                if (top_k == 0 or top_k >= V or top_k > 1024) {
                    const cutoff_p = probs[tmp_idx[keep - 1]];
                    while (keep < k_lim and probs[tmp_idx[keep]] == cutoff_p) : (keep += 1) {}
                }
                break;
            }
        }
        if (keep == 0) keep = 1;
        for (keep..V) |i| probs[tmp_idx[i]] = 0.0;
        var sum: f64 = 0.0;
        for (0..keep) |i| sum += probs[tmp_idx[i]];
        if (sum > 0.0) {
            const inv = 1.0 / sum;
            for (0..keep) |i| probs[tmp_idx[i]] *= inv;
        }
        return;
    }

    // Large vocabulary: exact O(V) threshold pruning / MSB radix cutoff (zero full-vocab sort).
    var max_p: f64 = 0.0;
    var sum_all: f64 = 0.0;
    for (probs) |p| {
        if (p > max_p) max_p = p;
        sum_all += p;
    }
    if (!(sum_all > 0.0) or !(max_p > 0.0)) return;

    if (k_lim == V) {
        // Pure top_p: 1-pass geometric threshold probe catches peaked LLM distributions
        // in O(V) scan + O(200) sort. Theorem: if sum(p >= tau) >= top_p * sum_all, then
        // p_cut >= tau strictly, so all ties with p_cut lie inside {p >= tau}.
        const target_p = top_p * sum_all;
        const ratios = [_]f64{ 1.0e-1, 1.0e-2, 1.0e-3, 1.0e-4, 1.0e-5, 1.0e-6 };
        var bsum: [ratios.len]f64 = @splat(0.0);
        var bcnt: [ratios.len]usize = @splat(0);
        var thrs: [ratios.len]f64 = undefined;
        for (ratios, 0..) |r, ri| thrs[ri] = max_p * r;
        for (probs) |p| {
            if (p < thrs[ratios.len - 1]) continue;
            inline for (0..ratios.len) |ri| {
                if (p >= thrs[ri]) {
                    bsum[ri] += p;
                    bcnt[ri] += 1;
                }
            }
        }
        var chosen_thr: ?f64 = null;
        for (0..ratios.len) |ri| {
            if (bsum[ri] >= target_p and bcnt[ri] <= 2048) {
                chosen_thr = thrs[ri];
                break;
            }
        }
        if (chosen_thr) |thr| {
            var m: usize = 0;
            for (probs, 0..) |p, i| {
                if (p >= thr) {
                    tmp_idx[m] = i;
                    m += 1;
                }
            }
            const Ctx = struct { p: []const f64 };
            std.mem.sort(usize, tmp_idx[0..m], Ctx{ .p = probs }, struct {
                fn lessThan(ctx: Ctx, a: usize, b: usize) bool {
                    return ctx.p[a] > ctx.p[b];
                }
            }.lessThan);
            var keep: usize = 0;
            var cum: f64 = 0.0;
            while (keep < m) {
                cum += probs[tmp_idx[keep]];
                keep += 1;
                if (cum >= target_p) {
                    const cutoff_p = probs[tmp_idx[keep - 1]];
                    while (keep < m and probs[tmp_idx[keep]] == cutoff_p) : (keep += 1) {}
                    break;
                }
            }
            if (keep == 0) keep = 1;
            var saved_v: [2048]f64 = undefined;
            var kept_sum: f64 = 0.0;
            for (0..keep) |j| {
                const v = probs[tmp_idx[j]];
                saved_v[j] = v;
                kept_sum += v;
            }
            @memset(probs, 0.0);
            if (kept_sum > 0.0) {
                const inv = 1.0 / kept_sum;
                for (0..keep) |j| probs[tmp_idx[j]] = saved_v[j] * inv;
            } else {
                for (0..keep) |j| probs[tmp_idx[j]] = saved_v[j];
            }
            return;
        }
        // Flat/large-nucleus fallback: exact O(V) MSB radix cutoff on f64 bits.
        const p_cut = radixCutoffTopPNonNegF64(probs, 0.0, target_p);
        var kept_sum: f64 = 0.0;
        for (probs) |*p| {
            if (p.* >= p_cut) {
                kept_sum += p.*;
            } else {
                p.* = 0.0;
            }
        }
        if (kept_sum > 0.0) {
            const inv = 1.0 / kept_sum;
            for (probs) |*p| {
                if (p.* > 0.0) p.* *= inv;
            }
        }
        return;
    }

    // top_k < V: exact O(V) MSB radix select for p_k.
    const p_k = radixSelectTopKNonNegF64(probs, k_lim);
    var n_above: usize = 0;
    var sum_above: f64 = 0.0;
    for (probs) |p| {
        if (p > p_k) {
            n_above += 1;
            sum_above += p;
        }
    }
    const need_eq = k_lim -| n_above;
    if (!use_top_p) {
        var eq_left = need_eq;
        var kept_sum: f64 = 0.0;
        for (probs) |*p| {
            const pv = p.*;
            if (pv > p_k) {
                kept_sum += pv;
            } else if (pv == p_k and eq_left > 0) {
                eq_left -= 1;
                kept_sum += pv;
            } else {
                p.* = 0.0;
            }
        }
        if (kept_sum > 0.0) {
            const inv = 1.0 / kept_sum;
            for (probs) |*p| {
                if (p.* > 0.0) p.* *= inv;
            }
        }
        return;
    }

    // top_k < V AND use_top_p: compute exact tot_k and cutoff.
    const tot_k: f64 = sum_above + @as(f64, @floatFromInt(need_eq)) * p_k;
    const target_p = top_p * tot_k;
    if (k_lim <= 1024 and n_above <= 1024) {
        // Exact tie-count semantics matching top_k <= 1024 (no tie expansion past k_lim).
        var m: usize = 0;
        var eq_left = need_eq;
        for (probs, 0..) |p, i| {
            if (p > p_k) {
                tmp_idx[m] = i;
                m += 1;
            } else if (p == p_k and eq_left > 0) {
                eq_left -= 1;
                tmp_idx[m] = i;
                m += 1;
            }
        }
        const Ctx = struct { p: []const f64 };
        std.mem.sort(usize, tmp_idx[0..m], Ctx{ .p = probs }, struct {
            fn lessThan(ctx: Ctx, a: usize, b: usize) bool {
                return ctx.p[a] > ctx.p[b] or (ctx.p[a] == ctx.p[b] and a < b);
            }
        }.lessThan);
        var tot_k_exact: f64 = 0.0;
        for (0..m) |j| tot_k_exact += probs[tmp_idx[j]];
        const target_p_exact = top_p * tot_k_exact;
        var keep: usize = 0;
        var cum: f64 = 0.0;
        while (keep < m) {
            cum += probs[tmp_idx[keep]];
            keep += 1;
            if (cum >= target_p_exact) break;
        }
        if (keep == 0) keep = 1;
        var saved_v: [1024]f64 = undefined;
        var kept_sum: f64 = 0.0;
        for (0..keep) |j| {
            const v = probs[tmp_idx[j]];
            saved_v[j] = v;
            kept_sum += v;
        }
        @memset(probs, 0.0);
        if (kept_sum > 0.0) {
            const inv = 1.0 / kept_sum;
            for (0..keep) |j| probs[tmp_idx[j]] = saved_v[j] * inv;
        } else {
            for (0..keep) |j| probs[tmp_idx[j]] = saved_v[j];
        }
        return;
    }

    const p_cut = radixCutoffTopPNonNegF64(probs, p_k, target_p);
    if (p_cut > p_k) {
        var kept_sum: f64 = 0.0;
        for (probs) |*p| {
            if (p.* >= p_cut) {
                kept_sum += p.*;
            } else {
                p.* = 0.0;
            }
        }
        if (kept_sum > 0.0) {
            const inv = 1.0 / kept_sum;
            for (probs) |*p| {
                if (p.* > 0.0) p.* *= inv;
            }
        }
    } else {
        // Cutoff landed on p_k: keep all > p_k and exactly need_eq entries equal to p_k
        // (or all ties if top_k > 1024 — bounded by k_lim in original, so cap at need_eq).
        var eq_left = need_eq;
        var kept_sum: f64 = 0.0;
        for (probs) |*p| {
            const pv = p.*;
            if (pv > p_k) {
                kept_sum += pv;
            } else if (pv == p_k and eq_left > 0) {
                eq_left -= 1;
                kept_sum += pv;
            } else {
                p.* = 0.0;
            }
        }
        if (kept_sum > 0.0) {
            const inv = 1.0 / kept_sum;
            for (probs) |*p| {
                if (p.* > 0.0) p.* *= inv;
            }
        }
    }
}

pub fn verifyStochastic(
    allocator: std.mem.Allocator,
    draft_tokens: []const u32,
    draft_logits_rows: []const f32,
    target_logits_rows: []const f32,
    vocab_size: usize,
    temp: f64,
    rng_state: *u64,
) !VerifyResult {
    const k = draft_tokens.len;
    std.debug.assert(draft_logits_rows.len == k * vocab_size);
    std.debug.assert(target_logits_rows.len == (k + 1) * vocab_size);
    const p = try allocator.alloc(f64, vocab_size);
    defer allocator.free(p);
    const q = try allocator.alloc(f64, vocab_size);
    defer allocator.free(q);

    for (0..k) |i| {
        softmaxTempF64(target_logits_rows[i * vocab_size ..][0..vocab_size], temp, p);
        softmaxTempF64(draft_logits_rows[i * vocab_size ..][0..vocab_size], temp, q);
        const dt = draft_tokens[i];
        const pv = p[dt];
        const qv = q[dt];
        const r = nextRandU01(rng_state);
        if (qv > 0.0 and r * qv < pv) continue;

        var res_sum: f64 = 0.0;
        for (0..vocab_size) |v| {
            const d = @max(0.0, p[v] - q[v]);
            p[v] = d;
            res_sum += d;
        }
        if (res_sum > 0.0) {
            const inv = 1.0 / res_sum;
            for (p) |*pv_ref| pv_ref.* *= inv;
            return .{ .n_accepted = i, .bonus_or_fix_tok = sampleCategorical(p, rng_state) };
        }
        softmaxTempF64(target_logits_rows[i * vocab_size ..][0..vocab_size], temp, p);
        return .{ .n_accepted = i, .bonus_or_fix_tok = sampleCategorical(p, rng_state) };
    }
    softmaxTempF64(target_logits_rows[k * vocab_size ..][0..vocab_size], temp, p);
    return .{ .n_accepted = k, .bonus_or_fix_tok = sampleCategorical(p, rng_state) };
}

pub const VerifyScratch = struct {
    p: []f64 = &.{},
    q: []f64 = &.{},
    t_row: []f32 = &.{},
    d_row: []f32 = &.{},
    tmp_idx: []usize = &.{},

    pub fn ensure(self: *VerifyScratch, allocator: std.mem.Allocator, vocab_size: usize) !void {
        if (self.p.len >= vocab_size) return;
        self.deinit(allocator);
        self.p = try allocator.alloc(f64, vocab_size);
        errdefer self.deinit(allocator);
        self.q = try allocator.alloc(f64, vocab_size);
        self.t_row = try allocator.alloc(f32, vocab_size);
        self.d_row = try allocator.alloc(f32, vocab_size);
        self.tmp_idx = try allocator.alloc(usize, vocab_size);
    }

    pub fn deinit(self: *VerifyScratch, allocator: std.mem.Allocator) void {
        if (self.p.len > 0) allocator.free(self.p);
        if (self.q.len > 0) allocator.free(self.q);
        if (self.t_row.len > 0) allocator.free(self.t_row);
        if (self.d_row.len > 0) allocator.free(self.d_row);
        if (self.tmp_idx.len > 0) allocator.free(self.tmp_idx);
        self.* = .{};
    }
};

fn fillSoftcappedRow(raw_row: []const f32, out_sc: []f32, sc: f32) void {
    if (sc > 0.0) {
        for (raw_row, 0..) |rv, vi| {
            out_sc[vi] = util.sampling.applySoftcap(rv, sc);
        }
    } else {
        @memcpy(out_sc, raw_row);
    }
}

pub fn verifyStochasticFiltered(
    allocator: std.mem.Allocator,
    draft_tokens: []const u32,
    draft_logits_f16: []const u16,
    hot_ids: ?[]const u32,
    target_logits_f32: []const f32,
    vocab_size: usize,
    softcap: f32,
    temp: f64,
    top_k: u32,
    top_p: f64,
    rng_state: *u64,
) !VerifyResult {
    var vs: VerifyScratch = .{};
    defer vs.deinit(allocator);
    return verifyStochasticFilteredWithScratch(
        allocator,
        &vs,
        draft_tokens,
        draft_logits_f16,
        hot_ids,
        target_logits_f32,
        vocab_size,
        softcap,
        temp,
        top_k,
        top_p,
        rng_state,
    );
}

pub fn verifyStochasticFilteredWithScratch(
    allocator: std.mem.Allocator,
    vs: *VerifyScratch,
    draft_tokens: []const u32,
    draft_logits_f16: []const u16,
    hot_ids: ?[]const u32,
    target_logits_f32: []const f32,
    vocab_size: usize,
    softcap: f32,
    temp: f64,
    top_k: u32,
    top_p: f64,
    rng_state: *u64,
) !VerifyResult {
    const k = draft_tokens.len;
    const d_vocab = if (hot_ids) |h| h.len else vocab_size;
    std.debug.assert(draft_logits_f16.len == k * d_vocab);
    std.debug.assert(target_logits_f32.len == (k + 1) * vocab_size);

    try vs.ensure(allocator, vocab_size);
    const p = vs.p[0..vocab_size];
    const q = vs.q[0..vocab_size];
    const t_row = vs.t_row[0..vocab_size];
    const d_row = vs.d_row[0..vocab_size];
    const tmp_idx = vs.tmp_idx[0..vocab_size];

    for (0..k) |i| {
        fillSoftcappedRow(target_logits_f32[i * vocab_size ..][0..vocab_size], t_row, softcap);
        softmaxTempF64(t_row, temp, p);
        applyTopKTopP(p, top_k, top_p, tmp_idx);

        const src_d = draft_logits_f16[i * d_vocab ..][0..d_vocab];
        if (hot_ids) |hids| {
            @memset(d_row, -1.0e30);
            for (hids, 0..) |gid, li| {
                d_row[gid] = @floatCast(@as(f16, @bitCast(src_d[li])));
            }
        } else {
            for (src_d, 0..) |hv, vi| {
                d_row[vi] = @floatCast(@as(f16, @bitCast(hv)));
            }
        }
        softmaxTempF64(d_row, temp, q);
        applyTopKTopP(q, top_k, top_p, tmp_idx);

        const dt = draft_tokens[i];
        const pv = p[dt];
        const qv = q[dt];
        const r = nextRandU01(rng_state);
        if (qv > 0.0 and r * qv < pv) continue;

        var res_sum: f64 = 0.0;
        for (0..vocab_size) |v| {
            res_sum += @max(0.0, p[v] - q[v]);
        }
        if (res_sum > 0.0) {
            for (0..vocab_size) |v| p[v] = @max(0.0, p[v] - q[v]) / res_sum;
            return .{ .n_accepted = i, .bonus_or_fix_tok = sampleCategorical(p, rng_state) };
        }
        fillSoftcappedRow(target_logits_f32[i * vocab_size ..][0..vocab_size], t_row, softcap);
        softmaxTempF64(t_row, temp, p);
        applyTopKTopP(p, top_k, top_p, tmp_idx);
        return .{ .n_accepted = i, .bonus_or_fix_tok = sampleCategorical(p, rng_state) };
    }

    fillSoftcappedRow(target_logits_f32[k * vocab_size ..][0..vocab_size], t_row, softcap);
    softmaxTempF64(t_row, temp, p);
    applyTopKTopP(p, top_k, top_p, tmp_idx);
    return .{ .n_accepted = k, .bonus_or_fix_tok = sampleCategorical(p, rng_state) };
}

/// Lossless stochastic speculative verification when each draft position has a per-step
/// sparse candidate list (`cand_ids[i, 0..cand_k]`, `realized_scores[i, 0..cand_k]`,
/// as in DFlash2's path-conditioned candidate selector).
pub fn verifyStochasticSparseTopKWithScratch(
    allocator: std.mem.Allocator,
    vs: *VerifyScratch,
    draft_tokens: []const u32,
    cand_ids: []const u32,
    realized_scores: []const f32,
    cand_k: usize,
    target_logits_f32: []const f32,
    vocab_size: usize,
    softcap: f32,
    temp: f64,
    top_k: u32,
    top_p: f64,
    rng_state: *u64,
) !VerifyResult {
    const k = draft_tokens.len;
    std.debug.assert(cand_k > 0 and cand_k <= 64);
    std.debug.assert(cand_ids.len == k * cand_k);
    std.debug.assert(realized_scores.len == k * cand_k);
    std.debug.assert(target_logits_f32.len == (k + 1) * vocab_size);

    // Fast sparse L1 path when target nucleus fits in <= 1024 entries.
    var start_i: usize = 0;
    var bonus_only = false;
    var q_sparse: [64]f64 = undefined;
    var q_idx: [64]usize = undefined;
    if (vocab_size > 512 and top_k == 0 and top_p > 0.0 and top_p < 1.0) {
        var p_sp: SparseProbRow = .{};
        var all_sparse = true;
        while (start_i < k) : (start_i += 1) {
            const t_slice = target_logits_f32[start_i * vocab_size ..][0..vocab_size];
            if (!tryPrepareSparseProbRowFromLogits(t_slice, softcap, temp, top_k, top_p, null, &p_sp)) {
                all_sparse = false;
                break;
            }
            const c_row = cand_ids[start_i * cand_k ..][0..cand_k];
            const s_row = realized_scores[start_i * cand_k ..][0..cand_k];
            softmaxTempF64(s_row, temp, q_sparse[0..cand_k]);
            applyTopKTopP(q_sparse[0..cand_k], top_k, top_p, q_idx[0..cand_k]);

            const dt = draft_tokens[start_i];
            const pv = p_sp.lookup(dt);
            var qv: f64 = 0.0;
            for (c_row, 0..) |cid, j| {
                if (cid == dt) qv += q_sparse[j];
            }
            const r = nextRandU01(rng_state);
            if (qv > 0.0 and r * qv < pv) continue;

            var r_ids: [MAX_SPARSE_PROB_LEN]u32 = undefined;
            var r_probs: [MAX_SPARSE_PROB_LEN]f64 = undefined;
            var r_len: usize = 0;
            var res_sum: f64 = 0.0;
            for (p_sp.ids[0..p_sp.len], p_sp.probs[0..p_sp.len]) |pid, pval| {
                var qval: f64 = 0.0;
                for (c_row, 0..) |cid, j| {
                    if (cid == pid) qval += q_sparse[j];
                }
                const d = pval - qval;
                if (d > 0.0) {
                    r_ids[r_len] = pid;
                    r_probs[r_len] = d;
                    r_len += 1;
                    res_sum += d;
                }
            }
            if (res_sum > 0.0 and r_len > 0) {
                const u = nextRandU01(rng_state) * res_sum;
                var cum: f64 = 0.0;
                for (r_ids[0..r_len], r_probs[0..r_len]) |rid, rp| {
                    cum += rp;
                    if (u < cum) return .{ .n_accepted = start_i, .bonus_or_fix_tok = rid };
                }
                return .{ .n_accepted = start_i, .bonus_or_fix_tok = r_ids[r_len - 1] };
            }
            return .{ .n_accepted = start_i, .bonus_or_fix_tok = p_sp.sample(rng_state) };
        }
        if (all_sparse) {
            const t_bonus = target_logits_f32[k * vocab_size ..][0..vocab_size];
            if (tryPrepareSparseProbRowFromLogits(t_bonus, softcap, temp, top_k, top_p, null, &p_sp)) {
                return .{ .n_accepted = k, .bonus_or_fix_tok = p_sp.sample(rng_state) };
            }
            bonus_only = true;
        }
    }

    try vs.ensure(allocator, vocab_size);
    const p = vs.p[0..vocab_size];
    const q = vs.q[0..vocab_size];
    const t_row = vs.t_row[0..vocab_size];
    const tmp_idx = vs.tmp_idx[0..vocab_size];

    if (!bonus_only) {
        for (start_i..k) |i| {
            fillSoftcappedRow(target_logits_f32[i * vocab_size ..][0..vocab_size], t_row, softcap);
            softmaxTempF64(t_row, temp, p);
            applyTopKTopP(p, top_k, top_p, tmp_idx);

            const c_row = cand_ids[i * cand_k ..][0..cand_k];
            const s_row = realized_scores[i * cand_k ..][0..cand_k];
            softmaxTempF64(s_row, temp, q_sparse[0..cand_k]);
            applyTopKTopP(q_sparse[0..cand_k], top_k, top_p, q_idx[0..cand_k]);

            const dt = draft_tokens[i];
            const pv = p[dt];
            var qv: f64 = 0.0;
            for (c_row, 0..) |cid, j| {
                if (cid == dt) qv += q_sparse[j];
            }
            const r = nextRandU01(rng_state);
            if (qv > 0.0 and r * qv < pv) continue;

            @memcpy(q, p);
            for (c_row, 0..) |cid, j| {
                if (cid < vocab_size) {
                    q[cid] = @max(0.0, q[cid] - q_sparse[j]);
                }
            }
            var res_sum: f64 = 0.0;
            for (0..vocab_size) |v| res_sum += q[v];
            if (res_sum > 0.0) {
                const inv = 1.0 / res_sum;
                for (0..vocab_size) |v| p[v] = q[v] * inv;
                return .{ .n_accepted = i, .bonus_or_fix_tok = sampleCategorical(p, rng_state) };
            }
            return .{ .n_accepted = i, .bonus_or_fix_tok = sampleCategorical(p, rng_state) };
        }
    }

    fillSoftcappedRow(target_logits_f32[k * vocab_size ..][0..vocab_size], t_row, softcap);
    softmaxTempF64(t_row, temp, p);
    applyTopKTopP(p, top_k, top_p, tmp_idx);
    return .{ .n_accepted = k, .bonus_or_fix_tok = sampleCategorical(p, rng_state) };
}

pub const MAX_SPARSE_PROB_LEN: usize = 1024;

pub const SparseProbRow = struct {
    ids: [MAX_SPARSE_PROB_LEN]u32 = undefined,
    probs: [MAX_SPARSE_PROB_LEN]f64 = undefined,
    len: usize = 0,

    pub inline fn lookup(self: *const SparseProbRow, id: u32) f64 {
        for (self.ids[0..self.len], self.probs[0..self.len]) |sid, sp| {
            if (sid == id) return sp;
        }
        return 0.0;
    }

    pub fn sample(self: *const SparseProbRow, rng_state: *u64) u32 {
        const u = nextRandU01(rng_state);
        var cum: f64 = 0.0;
        for (self.ids[0..self.len], self.probs[0..self.len]) |sid, sp| {
            cum += sp;
            if (u < cum) return sid;
        }
        return if (self.len > 0) self.ids[self.len - 1] else 0;
    }
};

const SP_VEC_LEN: usize = 8;
const SpF32Vec = @Vector(SP_VEC_LEN, f32);
const SpU32Vec = @Vector(SP_VEC_LEN, u32);

inline fn spSanitizeVec(v: SpF32Vec) SpF32Vec {
    const neg: SpF32Vec = @splat(-1.0e30);
    return @select(f32, v == v, v, neg);
}

inline fn spRawThresholdForDelta(g_max_64: f64, delta_mul_t: f64, softcap: f32) ?f32 {
    const target_y: f64 = g_max_64 - delta_mul_t;
    var thr: f32 = undefined;
    if (softcap > 0.0) {
        const sc_64: f64 = softcap;
        if (target_y <= -sc_64) return -std.math.inf(f32);
        if (target_y >= sc_64) return null;
        const raw_est: f64 = sc_64 * std.math.atanh(target_y / sc_64);
        if (!std.math.isFinite(raw_est)) return -std.math.inf(f32);
        thr = @floatCast(raw_est);
        // Fall back unless applySoftcap(thr, softcap) <= target_y is actually established
        // (very small positive temperatures can leave f32 softcap on a flat plateau).
        var guard: u32 = 0;
        while (guard < 4 and @as(f64, util.sampling.applySoftcap(thr, softcap)) > target_y) : (guard += 1) {
            thr = std.math.nextAfter(f32, thr, -std.math.inf(f32));
        }
        if (!std.math.isFinite(thr) or @as(f64, util.sampling.applySoftcap(thr, softcap)) > target_y) return null;
    } else {
        thr = @floatCast(target_y);
        if (@as(f64, thr) > target_y) {
            thr = std.math.nextAfter(f32, thr, -std.math.inf(f32));
        }
        if (@as(f64, thr) > target_y) return null;
    }
    return thr;
}

/// Provably exact SIMD sparse probability builder for `top_k == 0, 0 < top_p < 1`.
/// Returns `true` and fills `out` (normalized, sorted descending by logit, exact ties
/// preserved) when the nucleus is provably contained inside the top-1024 candidate set.
/// Returns `false` when the distribution is flat / wide-nucleus / non-finite so the caller
/// can fall back cleanly to the exact O(V) dense path.
pub fn tryPrepareSparseProbRowFromLogits(
    raw_logits: []const f32,
    softcap: f32,
    temp: f64,
    top_k: u32,
    top_p: f64,
    mask_token_id_opt: ?u32,
    out: *SparseProbRow,
) bool {
    const n = raw_logits.len;
    if (n == 0 or !(temp > 0.0) or !std.math.isFinite(temp)) return false;
    const use_top_p = (top_p > 0.0 and top_p < 1.0);
    if (!use_top_p or (top_k != 0 and top_k < n)) return false;

    // Pass 1: SIMD max (respecting optional mask_token_id).
    var raw_max: f32 = -1.0e30;
    var i: usize = 0;
    if (mask_token_id_opt == null and n >= SP_VEC_LEN) {
        var vmax = spSanitizeVec(raw_logits[0..SP_VEC_LEN].*);
        i = SP_VEC_LEN;
        while (i + SP_VEC_LEN <= n) : (i += SP_VEC_LEN) {
            vmax = @max(vmax, spSanitizeVec(raw_logits[i..][0..SP_VEC_LEN].*));
        }
        raw_max = @reduce(.Max, vmax);
    }
    while (i < n) : (i += 1) {
        if (mask_token_id_opt) |mid| {
            if (@as(u32, @intCast(i)) == mid) continue;
        }
        const v = util.sampling.sanitizeLogit(raw_logits[i]);
        if (v > raw_max) raw_max = v;
    }
    if (!std.math.isFinite(raw_max) or !(raw_max > -1.0e29)) return false;

    const g_max_64: f64 = util.sampling.applySoftcap(raw_max, softcap);
    const inv_t: f64 = 1.0 / temp;
    const t0 = spRawThresholdForDelta(g_max_64, 14.0 * temp, softcap) orelse return false;
    const t1 = spRawThresholdForDelta(g_max_64, 18.0 * temp, softcap) orelse return false;
    const t2 = spRawThresholdForDelta(g_max_64, 22.0 * temp, softcap) orelse return false;
    const t3 = spRawThresholdForDelta(g_max_64, 28.0 * temp, softcap) orelse return false;
    if (!std.math.isFinite(t0)) return false;

    const w0_ub: f64 = 8.315287191035688e-7; // exp(-14) * (1 + 1e-12)
    const w1_ub: f64 = 1.5229979744712645e-8; // exp(-18) * (1 + 1e-12)
    const w2_ub: f64 = 2.7894680928689275e-10; // exp(-22) * (1 + 1e-12)
    const w3_ub: f64 = 6.91440010694021e-13; // exp(-28) * (1 + 1e-12)

    const Cand = struct { v: f32, w: f64, id: u32 };
    var cands: [MAX_SPARSE_PROB_LEN]Cand = undefined;
    var n0: usize = 0;

    const tv0: SpF32Vec = @splat(t0);
    const tv1: SpF32Vec = @splat(t1);
    const tv2: SpF32Vec = @splat(t2);
    const tv3: SpF32Vec = @splat(t3);
    const ones: SpU32Vec = @splat(1);
    const zeros: SpU32Vec = @splat(0);
    var v_ge1: SpU32Vec = @splat(0);
    var v_ge2: SpU32Vec = @splat(0);
    var v_ge3: SpU32Vec = @splat(0);

    var j: usize = 0;
    while (j + SP_VEC_LEN <= n) : (j += SP_VEC_LEN) {
        const v = spSanitizeVec(raw_logits[j..][0..SP_VEC_LEN].*);
        if (@reduce(.Or, v >= tv0)) {
            inline for (0..SP_VEC_LEN) |lane| {
                const idx_u32: u32 = @intCast(j + lane);
                const is_masked = if (mask_token_id_opt) |mid| (idx_u32 == mid) else false;
                if (!is_masked and v[lane] >= t0) {
                    if (n0 >= MAX_SPARSE_PROB_LEN) return false;
                    cands[n0] = .{ .v = v[lane], .w = 0.0, .id = idx_u32 };
                    n0 += 1;
                }
            }
        }
        v_ge1 +%= @select(u32, v >= tv1, ones, zeros);
        v_ge2 +%= @select(u32, v >= tv2, ones, zeros);
        v_ge3 +%= @select(u32, v >= tv3, ones, zeros);
    }
    var c_ge1: u64 = @reduce(.Add, @as(@Vector(SP_VEC_LEN, u64), v_ge1));
    var c_ge2: u64 = @reduce(.Add, @as(@Vector(SP_VEC_LEN, u64), v_ge2));
    var c_ge3: u64 = @reduce(.Add, @as(@Vector(SP_VEC_LEN, u64), v_ge3));
    while (j < n) : (j += 1) {
        const idx_u32: u32 = @intCast(j);
        if (mask_token_id_opt) |mid| {
            if (idx_u32 == mid) continue;
        }
        const rv = util.sampling.sanitizeLogit(raw_logits[j]);
        if (rv >= t0) {
            if (n0 >= MAX_SPARSE_PROB_LEN) return false;
            cands[n0] = .{ .v = rv, .w = 0.0, .id = idx_u32 };
            n0 += 1;
        }
        if (rv >= t1) c_ge1 += 1;
        if (rv >= t2) c_ge2 += 1;
        if (rv >= t3) c_ge3 += 1;
    }
    if (n0 == 0) return false;

    const c1: f64 = @floatFromInt(c_ge1 -| n0);
    const c2: f64 = @floatFromInt(c_ge2 -| c_ge1);
    const c3: f64 = @floatFromInt(c_ge3 -| c_ge2);
    const c4: f64 = @floatFromInt(@as(u64, n) -| c_ge3);
    const tail_ub: f64 = c1 * w0_ub + c2 * w1_ub + c3 * w2_ub + c4 * w3_ub;

    var sum_c: f64 = 0.0;
    for (cands[0..n0]) |*cd| {
        const sv = util.sampling.applySoftcap(cd.v, softcap);
        cd.v = sv;
        const w = @exp((@as(f64, sv) - g_max_64) * inv_t);
        cd.w = w;
        sum_c += w;
    }
    if (!(sum_c > 0.0)) return false;

    std.mem.sort(Cand, cands[0..n0], {}, struct {
        fn lessThan(_: void, x: Cand, y: Cand) bool {
            return x.v > y.v or (x.v == y.v and x.id < y.id);
        }
    }.lessThan);

    const tgt_lo: f64 = top_p * sum_c;
    const tgt_hi: f64 = top_p * (sum_c + tail_ub);
    var psum: f64 = 0.0;
    var keep: usize = 0;
    while (keep < n0) {
        const grp_v = cands[keep].v;
        while (keep < n0 and cands[keep].v == grp_v) : (keep += 1) {
            psum += cands[keep].w;
        }
        if (psum >= tgt_lo) {
            if (psum < tgt_hi) return false;
            break;
        }
    }
    if (keep == 0 or psum < tgt_hi) return false;

    const inv_sum = 1.0 / psum;
    for (0..keep) |idx| {
        out.ids[idx] = cands[idx].id;
        out.probs[idx] = cands[idx].w * inv_sum;
    }
    out.len = keep;
    return true;
}

/// Samples from residual `max(0, p_sp - q_sp)` over the union of two sparse rows.
/// Returns `null` if the residual sum is non-positive.
pub fn sampleSparseResidual(
    p_sp: *const SparseProbRow,
    q_sp: *const SparseProbRow,
    rng_state: *u64,
) ?u32 {
    var r_ids: [MAX_SPARSE_PROB_LEN]u32 = undefined;
    var r_probs: [MAX_SPARSE_PROB_LEN]f64 = undefined;
    var r_len: usize = 0;
    var res_sum: f64 = 0.0;
    for (p_sp.ids[0..p_sp.len], p_sp.probs[0..p_sp.len]) |pid, pv| {
        const qv = q_sp.lookup(pid);
        const d = pv - qv;
        if (d > 0.0) {
            r_ids[r_len] = pid;
            r_probs[r_len] = d;
            r_len += 1;
            res_sum += d;
        }
    }
    if (!(res_sum > 0.0) or r_len == 0) return null;
    const u = nextRandU01(rng_state) * res_sum;
    var cum: f64 = 0.0;
    for (r_ids[0..r_len], r_probs[0..r_len]) |rid, rp| {
        cum += rp;
        if (u < cum) return rid;
    }
    return r_ids[r_len - 1];
}

pub fn prepareProbRowFromLogits(
    raw_logits: []const f32,
    work_row: []f32,
    out_probs: []f64,
    tmp_idx: []usize,
    softcap: f32,
    temp: f64,
    top_k: u32,
    top_p: f64,
    mask_token_id_opt: ?u32,
) void {
    fillSoftcappedRow(raw_logits, work_row, softcap);
    if (mask_token_id_opt) |mid| {
        if (mid < work_row.len) work_row[mid] = -std.math.inf(f32);
    }
    softmaxTempF64(work_row, temp, out_probs);
    applyTopKTopP(out_probs, top_k, top_p, tmp_idx);
}

/// Lossless stochastic speculative verification when draft logits are full-vocab f32
/// (e.g. Qwen4 MTP sharing the target f32 LM head), optionally suppressing a draft mask token after softcapping.
pub fn verifyStochasticF32WithMaskAndScratch(
    allocator: std.mem.Allocator,
    vs: *VerifyScratch,
    draft_tokens: []const u32,
    draft_logits_f32: []const f32,
    target_logits_f32: []const f32,
    vocab_size: usize,
    softcap: f32,
    temp: f64,
    top_k: u32,
    top_p: f64,
    draft_mask_token_id: ?u32,
    rng_state: *u64,
) !VerifyResult {
    const k = draft_tokens.len;
    std.debug.assert(draft_logits_f32.len == k * vocab_size);
    std.debug.assert(target_logits_f32.len == (k + 1) * vocab_size);

    // Ultra-fast sparse L1 path: avoids 2 MiB softmax/sort/memset sweeps on every verify row.
    var start_i: usize = 0;
    var bonus_only = false;
    if (vocab_size > 512 and top_k == 0 and top_p > 0.0 and top_p < 1.0) {
        var p_sp: SparseProbRow = .{};
        var q_sp: SparseProbRow = .{};
        var all_sparse = true;
        while (start_i < k) : (start_i += 1) {
            const t_slice = target_logits_f32[start_i * vocab_size ..][0..vocab_size];
            const d_slice = draft_logits_f32[start_i * vocab_size ..][0..vocab_size];
            if (!tryPrepareSparseProbRowFromLogits(t_slice, softcap, temp, top_k, top_p, null, &p_sp) or
                !tryPrepareSparseProbRowFromLogits(d_slice, softcap, temp, top_k, top_p, draft_mask_token_id, &q_sp))
            {
                all_sparse = false;
                break;
            }
            const dt = draft_tokens[start_i];
            const pv = p_sp.lookup(dt);
            const qv = q_sp.lookup(dt);
            const r = nextRandU01(rng_state);
            if (qv > 0.0 and r * qv < pv) continue;
            if (sampleSparseResidual(&p_sp, &q_sp, rng_state)) |tok| {
                return .{ .n_accepted = start_i, .bonus_or_fix_tok = tok };
            }
            return .{ .n_accepted = start_i, .bonus_or_fix_tok = p_sp.sample(rng_state) };
        }
        if (all_sparse) {
            const t_bonus = target_logits_f32[k * vocab_size ..][0..vocab_size];
            if (tryPrepareSparseProbRowFromLogits(t_bonus, softcap, temp, top_k, top_p, null, &p_sp)) {
                return .{ .n_accepted = k, .bonus_or_fix_tok = p_sp.sample(rng_state) };
            }
            bonus_only = true;
        }
    }

    try vs.ensure(allocator, vocab_size);
    const p = vs.p[0..vocab_size];
    const q = vs.q[0..vocab_size];
    const t_row = vs.t_row[0..vocab_size];
    const d_row = vs.d_row[0..vocab_size];
    const tmp_idx = vs.tmp_idx[0..vocab_size];

    if (!bonus_only) {
        for (start_i..k) |i| {
            prepareProbRowFromLogits(target_logits_f32[i * vocab_size ..][0..vocab_size], t_row, p, tmp_idx, softcap, temp, top_k, top_p, null);
            prepareProbRowFromLogits(draft_logits_f32[i * vocab_size ..][0..vocab_size], d_row, q, tmp_idx, softcap, temp, top_k, top_p, draft_mask_token_id);

            const dt = draft_tokens[i];
            const pv = p[dt];
            const qv = q[dt];
            const r = nextRandU01(rng_state);
            if (qv > 0.0 and r * qv < pv) continue;

            var res_sum: f64 = 0.0;
            for (0..vocab_size) |v| {
                res_sum += @max(0.0, p[v] - q[v]);
            }
            if (res_sum > 0.0) {
                for (0..vocab_size) |v| p[v] = @max(0.0, p[v] - q[v]) / res_sum;
                return .{ .n_accepted = i, .bonus_or_fix_tok = sampleCategorical(p, rng_state) };
            }
            prepareProbRowFromLogits(target_logits_f32[i * vocab_size ..][0..vocab_size], t_row, p, tmp_idx, softcap, temp, top_k, top_p, null);
            return .{ .n_accepted = i, .bonus_or_fix_tok = sampleCategorical(p, rng_state) };
        }
    }

    prepareProbRowFromLogits(target_logits_f32[k * vocab_size ..][0..vocab_size], t_row, p, tmp_idx, softcap, temp, top_k, top_p, null);
    return .{ .n_accepted = k, .bonus_or_fix_tok = sampleCategorical(p, rng_state) };
}

/// Lossless stochastic speculative verification when draft logits are full-vocab f32
/// (e.g. Qwen4 MTP sharing the target f32 LM head).
pub fn verifyStochasticF32WithScratch(
    allocator: std.mem.Allocator,
    vs: *VerifyScratch,
    draft_tokens: []const u32,
    draft_logits_f32: []const f32,
    target_logits_f32: []const f32,
    vocab_size: usize,
    softcap: f32,
    temp: f64,
    top_k: u32,
    top_p: f64,
    rng_state: *u64,
) !VerifyResult {
    return verifyStochasticF32WithMaskAndScratch(
        allocator,
        vs,
        draft_tokens,
        draft_logits_f32,
        target_logits_f32,
        vocab_size,
        softcap,
        temp,
        top_k,
        top_p,
        null,
        rng_state,
    );
}

/// Cross-request acceptance prior tracker for speculative decoding.
/// Aggregates final acceptance EMAs from retired requests that had enough
/// verify steps (`min_observations`) using a running mean before settling into an
/// exponential moving average (`half_life_seqs`), so new requests inherit
/// workload-calibrated starting priors across prose/code/math shifts.
pub const SpecPriorTracker = struct {
    default_prior: f64 = 0.72,
    ema_prior: f64 = 0.72,
    half_life_seqs: f64 = 32.0,
    min_retired_seqs: u32 = 4,
    min_observations: u32 = 8,
    min_prior: f64 = 0.25,
    max_prior: f64 = 0.95,
    retired_count: u64 = 0,

    pub fn observeRetire(self: *SpecPriorTracker, final_ema: f64, verify_steps: u32) void {
        if (verify_steps < self.min_observations or !std.math.isFinite(final_ema)) return;
        const clamped = std.math.clamp(final_ema, self.min_prior, self.max_prior);
        const settle_floor = 1.0 - std.math.exp2(-1.0 / @max(1.0, self.half_life_seqs));
        const n_f: f64 = @floatFromInt(self.retired_count + 1);
        const w = @max(settle_floor, 1.0 / n_f);
        self.ema_prior = if (self.retired_count == 0)
            clamped
        else
            self.ema_prior + w * (clamped - self.ema_prior);
        self.retired_count += 1;
    }

    pub fn seedNewRequest(self: *const SpecPriorTracker) f64 {
        if (self.retired_count < self.min_retired_seqs) return self.default_prior;
        return std.math.clamp(self.ema_prior, self.min_prior, self.max_prior);
    }

    pub fn reset(self: *SpecPriorTracker) void {
        self.ema_prior = self.default_prior;
        self.retired_count = 0;
    }
};

/// Adaptive speculative draft-length controller with dynamic depth-0 bypass,
/// exponential cooldown probe backoff, and cross-request prior carry-over so
/// low-acceptance stretches avoid wasted draft passes while still recovering.
pub const AdaptiveSpecSchedule = struct {
    max_draft: u32 = 7,
    ema_accept: f64 = 0.72,
    trials_ema: f64 = 1.0,
    initial_ema: f64 = 0.72,
    decay: f64 = 0.85,
    min_ema: f64 = 0.35,
    cooldown_interval: u32 = 64,
    cooldown_steps: u32 = 0,
    probe_k: u32 = 1,
    verify_steps: u32 = 0,
    depth0_bypass: bool = false,
    probe_backoff_shift: u5 = 0,
    probe_backoff_max: u5 = 0,
    max_probe_interval: u32 = 512,
    k7_ema: f64 = 0.82,
    k5_ema: f64 = 0.68,
    k4_ema: f64 = 0.52,
    k3_ema: f64 = 2.0,
    k2_ema: f64 = 0.35,
    is_sparse_moe: bool = false,
    /// Optional calibrated hardware step-wall curve. When non-null, `selectK`
    /// selects the throughput-optimal depth via `adaptive_cost` (pure lossless).
    /// Remains null by default until per-model step-wall fits are captured.
    cost_model: ?*const adaptive_cost.StepCostModel = null,
    cost_min_draft: u32 = 2,

    pub fn effectiveProbeInterval(self: *const AdaptiveSpecSchedule) u32 {
        return driver.effectiveProbeInterval(
            self.cooldown_interval,
            self.probe_backoff_shift,
            self.probe_backoff_max,
            self.max_probe_interval,
        );
    }

    pub fn selectKDense(self: *const AdaptiveSpecSchedule, batch_size: u32) u32 {
        if (batch_size == 0 or batch_size >= 4) return 0;
        if (batch_size == 3) return if (self.ema_accept >= 0.75) @min(self.max_draft, 2) else 0;
        if (batch_size == 2) {
            if (self.ema_accept >= 0.65) return @min(self.max_draft, 3);
            if (self.ema_accept >= 0.45) return @min(self.max_draft, 2);
            return 0;
        }
        if (self.ema_accept >= self.k7_ema) return @min(self.max_draft, 7);
        if (self.ema_accept >= self.k5_ema) return @min(self.max_draft, 5);
        if (self.ema_accept >= self.k4_ema) return @min(self.max_draft, 4);
        if (self.ema_accept >= self.k3_ema) return @min(self.max_draft, 3);
        if (self.ema_accept >= self.k2_ema) return @min(self.max_draft, 2);
        if (self.ema_accept >= self.min_ema) return @min(self.max_draft, 1);
        return 0;
    }

    /// Sparse-MoE concurrency-adaptive depth schedule (MoESD-style):
    /// Preserves dense behavior for `c <= 3`, replaces the hard `c >= 4 => 0` cliff
    /// with a cost/acceptance-gated `k = 1..2` band for `c = 4..7` where sparse expert
    /// activation remains memory-bandwidth-bound, and tapers cleanly to `0` at `c >= 8`
    /// or low acceptance.
    pub fn selectKSparseMoe(self: *const AdaptiveSpecSchedule, batch_size: u32) u32 {
        if (batch_size == 0 or self.max_draft == 0) return 0;
        if (batch_size <= 3) return self.selectKDense(batch_size);
        if (batch_size >= 8) return 0;
        if (!std.math.isFinite(self.ema_accept) or self.ema_accept < self.min_ema) return 0;

        const alpha = std.math.clamp(self.ema_accept, 0.0, 1.0);
        const per_tok_overhead = 0.08 * @as(f64, @floatFromInt(batch_size));
        const min_speedup: f64 = 1.05;

        const gain_k1 = (1.0 + alpha) / (1.0 + per_tok_overhead);
        const gain_k2 = (1.0 + alpha + alpha * alpha) / (1.0 + 2.0 * per_tok_overhead);

        if (self.max_draft >= 2 and gain_k2 >= min_speedup and gain_k2 > gain_k1) {
            return 2;
        }
        if (gain_k1 >= min_speedup) {
            return 1;
        }
        return 0;
    }

    pub fn selectK(self: *const AdaptiveSpecSchedule, batch_size: u32) u32 {
        if (self.cost_model) |cm| {
            return self.selectKWithCostModel(cm, batch_size, self.cost_min_draft);
        }
        if (self.is_sparse_moe) return self.selectKSparseMoe(batch_size);
        return self.selectKDense(batch_size);
    }

    /// Cost-model-driven draft depth selection using `self.ema_accept` as both
    /// position-0 and pooled conditional acceptance estimate (unbiased when updated
    /// via `observeRenewal`). Reuses `adaptive_cost.selectBestKFromEstimates`.
    pub fn selectKWithCostModel(
        self: *const AdaptiveSpecSchedule,
        cost: *const adaptive_cost.StepCostModel,
        batch_size: u32,
        min_draft: u32,
    ) u32 {
        if (batch_size == 0 or self.max_draft == 0) return 0;
        const alpha = if (std.math.isFinite(self.ema_accept))
            std.math.clamp(self.ema_accept, 0.0, 1.0)
        else
            0.0;
        const est = [_]adaptive_cost.AcceptanceEstimate{.{ .first = alpha, .rest = alpha }};
        const may_stop = (self.verify_steps >= 4);
        return adaptive_cost.selectBestKFromEstimates(cost, batch_size, self.max_draft, &est, may_stop, .{
            .min_tokens = min_draft,
        });
    }

    /// Select draft count for a decode step; if below `min_ema` at small batch,
    /// enters depth-0 bypass and periodically emits a small re-probe (`probe_k`)
    /// after `effectiveProbeInterval()` non-speculative steps (with optional
    /// exponential backoff on repeated low-acceptance probes).
    pub fn stepSelectK(self: *AdaptiveSpecSchedule, batch_size: u32) u32 {
        const k = self.selectK(batch_size);
        if (k > 0) {
            self.cooldown_steps = 0;
            self.depth0_bypass = false;
            self.probe_backoff_shift = 0;
            return k;
        }
        const bypass_cap: u32 = if (self.is_sparse_moe) 7 else 2;
        if (batch_size > 0 and batch_size <= bypass_cap and self.max_draft > 0) {
            self.depth0_bypass = true;
            const interval = self.effectiveProbeInterval();
            if (interval > 0) {
                self.cooldown_steps +%= 1;
                if (self.cooldown_steps >= interval) {
                    self.cooldown_steps = 0;
                    if (self.probe_backoff_shift < self.probe_backoff_max) {
                        self.probe_backoff_shift += 1;
                    }
                    return @min(self.max_draft, @max(@as(u32, 1), self.probe_k));
                }
            }
        }
        return 0;
    }

    pub fn observe(self: *AdaptiveSpecSchedule, accepted: u32, drafted: u32) void {
        if (drafted == 0) return;
        const rate = @as(f64, @floatFromInt(accepted)) / @as(f64, @floatFromInt(drafted));
        driver.observeEmaWithBypass(
            &self.ema_accept,
            &self.verify_steps,
            &self.cooldown_steps,
            &self.depth0_bypass,
            &self.probe_backoff_shift,
            rate,
            self.decay,
            self.min_ema,
        );
    }

    /// Updates per-token conditional acceptance using the exact unbiased renewal
    /// ratio-of-EMAs `E[accepted] / E[trials]` where `trials = min(accepted + 1, drafted)`.
    /// Mirrors `#624`'s `MtpDepthState.observeTokenAlpha` to avoid both the
    /// `accepted / drafted` truncation bias and Jensen bias of averaging per-step ratios.
    pub fn observeRenewal(self: *AdaptiveSpecSchedule, accepted: u32, drafted: u32) void {
        if (drafted == 0) return;
        const trials: u32 = if (accepted < drafted) accepted + 1 else drafted;
        const acc_f: f64 = @floatFromInt(accepted);
        const tri_f: f64 = @floatFromInt(trials);
        const step_alpha = acc_f / tri_f;
        const d = self.decay;
        const prev_tri = if (self.trials_ema > 0.0) self.trials_ema else 1.0;
        const prev_acc = self.ema_accept * prev_tri;
        const new_tri = d * prev_tri + (1.0 - d) * tri_f;
        const new_acc = d * prev_acc + (1.0 - d) * acc_f;
        const was_bypassed = self.depth0_bypass;

        self.trials_ema = new_tri;
        self.ema_accept = if (new_tri > 0.0) new_acc / new_tri else 0.0;
        if (was_bypassed and step_alpha >= self.min_ema) {
            self.ema_accept = @max(self.ema_accept, self.min_ema);
        }
        self.verify_steps +|= 1;
        self.cooldown_steps = 0;
        if (self.ema_accept >= self.min_ema) {
            self.depth0_bypass = false;
            self.probe_backoff_shift = 0;
        }
    }

    pub fn resetForRequest(self: *AdaptiveSpecSchedule) void {
        self.resetWithPrior(self.initial_ema);
    }

    pub fn resetWithPrior(self: *AdaptiveSpecSchedule, prior_ema: f64) void {
        self.ema_accept = prior_ema;
        self.trials_ema = 1.0;
        self.cooldown_steps = 0;
        self.verify_steps = 0;
        self.depth0_bypass = false;
        self.probe_backoff_shift = 0;
    }

    pub fn observeRetire(self: *const AdaptiveSpecSchedule, prior: *SpecPriorTracker) void {
        prior.observeRetire(self.ema_accept, self.verify_steps);
    }

    pub fn seedFromPrior(self: *AdaptiveSpecSchedule, prior: *const SpecPriorTracker) void {
        self.resetWithPrior(prior.seedNewRequest());
    }
};

test "spec AdaptiveSpecSchedule recovers via cooldown and request reset" {
    var sched = AdaptiveSpecSchedule{
        .max_draft = 4,
        .ema_accept = 0.72,
        .initial_ema = 0.72,
        .cooldown_interval = 4,
    };
    for (0..30) |_| sched.observe(0, 4);
    try std.testing.expectEqual(@as(u32, 0), sched.selectK(1));
    try std.testing.expectEqual(@as(u32, 0), sched.stepSelectK(1));
    try std.testing.expectEqual(@as(u32, 0), sched.stepSelectK(1));
    try std.testing.expectEqual(@as(u32, 0), sched.stepSelectK(1));
    try std.testing.expectEqual(@as(u32, 1), sched.stepSelectK(1));
    sched.observe(1, 1);
    try std.testing.expect(sched.selectK(1) >= 2);

    for (0..30) |_| sched.observe(0, 4);
    try std.testing.expectEqual(@as(u32, 0), sched.selectK(1));
    sched.resetForRequest();
    try std.testing.expect(sched.selectK(1) >= 4);

    // 1-step MTP mode (max_draft = 1): selects K=1 until EMA drops below min_ema,
    // then cools down and re-probes.
    var mtp_sched = AdaptiveSpecSchedule{
        .max_draft = 1,
        .ema_accept = 0.70,
        .initial_ema = 0.70,
        .min_ema = 0.35,
        .cooldown_interval = 4,
        .probe_k = 1,
    };
    try std.testing.expectEqual(@as(u32, 1), mtp_sched.selectK(1));
    try std.testing.expectEqual(@as(u32, 1), mtp_sched.selectK(2));
    for (0..25) |_| mtp_sched.observe(0, 1);
    try std.testing.expectEqual(@as(u32, 0), mtp_sched.selectK(1));
    for (0..3) |_| try std.testing.expectEqual(@as(u32, 0), mtp_sched.stepSelectK(1));
    try std.testing.expectEqual(@as(u32, 1), mtp_sched.stepSelectK(1));

    var q4_sched = AdaptiveSpecSchedule{
        .max_draft = 3,
        .ema_accept = 0.65,
        .initial_ema = 0.65,
        .decay = 0.85,
        .min_ema = 0.42,
        .k2_ema = 0.74,
        .k3_ema = 0.88,
        .k4_ema = 2.0,
        .k5_ema = 2.0,
        .k7_ema = 2.0,
        .cooldown_interval = 24,
        .probe_k = 1,
    };
    try std.testing.expectEqual(@as(u32, 1), q4_sched.selectK(1));
    for (0..12) |_| q4_sched.observe(1, 1);
    try std.testing.expectEqual(@as(u32, 3), q4_sched.selectK(1));
    for (0..10) |_| q4_sched.observe(0, 3);
    try std.testing.expectEqual(@as(u32, 0), q4_sched.selectK(1));
}

test "spec depth-0 bypass exponential probe backoff and cross-request prior carry-over" {
    var prior = SpecPriorTracker{
        .default_prior = 0.72,
        .ema_prior = 0.72,
        .min_retired_seqs = 4,
        .min_observations = 8,
        .min_prior = 0.25,
        .max_prior = 0.92,
    };

    var sched = AdaptiveSpecSchedule{
        .max_draft = 5,
        .ema_accept = 0.72,
        .initial_ema = 0.72,
        .min_ema = 0.35,
        .cooldown_interval = 4,
        .probe_k = 1,
        .probe_backoff_max = 2,
        .max_probe_interval = 64,
    };

    // Collapse EMA below min_ema -> enters depth-0 bypass and backs off 4 -> 8 -> 16 on failed probes.
    for (0..25) |_| sched.observe(0, 4);
    try std.testing.expectEqual(@as(u32, 0), sched.selectK(1));
    try std.testing.expectEqual(@as(u32, 4), sched.effectiveProbeInterval());
    for (0..3) |_| try std.testing.expectEqual(@as(u32, 0), sched.stepSelectK(1));
    try std.testing.expect(sched.depth0_bypass);
    try std.testing.expectEqual(@as(u32, 1), sched.stepSelectK(1)); // 1st probe at 4
    sched.observe(0, 1); // failed probe
    try std.testing.expectEqual(@as(u32, 8), sched.effectiveProbeInterval());
    for (0..7) |_| try std.testing.expectEqual(@as(u32, 0), sched.stepSelectK(1));
    try std.testing.expectEqual(@as(u32, 1), sched.stepSelectK(1)); // 2nd probe at 8
    sched.observe(0, 1); // failed probe
    try std.testing.expectEqual(@as(u32, 16), sched.effectiveProbeInterval());

    // Successful probe clears depth-0 bypass and resets backoff shift to 0.
    sched.observe(1, 1);
    try std.testing.expect(!sched.depth0_bypass);
    try std.testing.expectEqual(@as(u5, 0), sched.probe_backoff_shift);
    try std.testing.expect(sched.stepSelectK(1) >= 2);

    // Short request (< min_observations) must not skew prior.
    var short_sched = AdaptiveSpecSchedule{ .ema_accept = 0.10, .verify_steps = 3 };
    short_sched.observeRetire(&prior);
    try std.testing.expectEqual(@as(u64, 0), prior.retired_count);
    try std.testing.expectApproxEqAbs(@as(f64, 0.72), prior.seedNewRequest(), 1e-6);

    // Four high-acceptance retired requests shift prior upward cleanly.
    for (0..4) |_| {
        var r = AdaptiveSpecSchedule{ .ema_accept = 0.90, .verify_steps = 16 };
        r.observeRetire(&prior);
    }
    try std.testing.expectEqual(@as(u64, 4), prior.retired_count);
    try std.testing.expect(prior.seedNewRequest() > 0.85);

    var seeded = AdaptiveSpecSchedule{};
    seeded.seedFromPrior(&prior);
    try std.testing.expect(seeded.ema_accept > 0.85);
    try std.testing.expectEqual(@as(u32, 0), seeded.verify_steps);
    try std.testing.expect(!seeded.depth0_bypass);

    // Low-acceptance workload shifts prior down smoothly, clamped at min_prior.
    for (0..32) |_| {
        var low_r = AdaptiveSpecSchedule{ .ema_accept = 0.05, .verify_steps = 16 };
        low_r.observeRetire(&prior);
    }
    try std.testing.expect(prior.seedNewRequest() >= prior.min_prior);
    try std.testing.expect(prior.seedNewRequest() < 0.45);
}

test "spec verifyGreedy and verifyStochasticF32WithScratch preserve target distribution" {
    const V: usize = 4;
    const draft_toks = [_]u32{ 1, 2 };
    var target_rows: [3 * V]f32 = .{
        -5.0, 4.0,  -5.0, -5.0,
        -5.0, -5.0, 5.0,  -5.0,
        -5.0, -5.0, -5.0, 6.0,
    };
    const gr = verifyGreedy(&draft_toks, &target_rows, V);
    try std.testing.expectEqual(@as(usize, 2), gr.n_accepted);
    try std.testing.expectEqual(@as(u32, 3), gr.bonus_or_fix_tok);

    var target_2rows: [2 * V]f32 = .{
        1.2,  0.3, -0.4, -0.9,
        -0.3, 0.9, 0.2,  -1.1,
    };
    const draft_row: [V]f32 = .{ 0.1, 1.4, -0.2, -1.0 };
    var p_exact: [V]f64 = undefined;
    var q_exact: [V]f64 = undefined;
    softmaxTempF64(target_2rows[0..V], 1.0, &p_exact);
    softmaxTempF64(&draft_row, 1.0, &q_exact);

    var vs: VerifyScratch = .{};
    defer vs.deinit(std.testing.allocator);
    var rng: u64 = 0x1234_5678_9abc_def0;
    var counts: [V]usize = .{ 0, 0, 0, 0 };
    const N: usize = 16_000;
    for (0..N) |_| {
        const dt = sampleCategorical(&q_exact, &rng);
        const res = try verifyStochasticF32WithScratch(
            std.testing.allocator,
            &vs,
            &[_]u32{dt},
            &draft_row,
            &target_2rows,
            V,
            0.0,
            1.0,
            0,
            1.0,
            &rng,
        );
        const tok = if (res.n_accepted >= 1) dt else res.bonus_or_fix_tok;
        counts[tok] += 1;
    }
    var tvd: f64 = 0.0;
    for (0..V) |v| {
        const emp = @as(f64, @floatFromInt(counts[v])) / @as(f64, @floatFromInt(N));
        tvd += 0.5 * @abs(emp - p_exact[v]);
    }
    try std.testing.expect(tvd < 0.015);

    // Sparse per-step candidate verification preserves exact target distribution too.
    const cand_ids = [_]u32{ 1, 0, 2 };
    const sparse_scores = [_]f32{ 1.4, 0.1, -0.2 };
    var q_sp: [3]f64 = undefined;
    softmaxTempF64(&sparse_scores, 1.0, &q_sp);
    var sp_counts: [V]usize = .{ 0, 0, 0, 0 };
    for (0..N) |_| {
        const pick = sampleCategorical(&q_sp, &rng);
        const dt = cand_ids[pick];
        const res = try verifyStochasticSparseTopKWithScratch(
            std.testing.allocator,
            &vs,
            &[_]u32{dt},
            &cand_ids,
            &sparse_scores,
            3,
            &target_2rows,
            V,
            0.0,
            1.0,
            0,
            1.0,
            &rng,
        );
        const tok = if (res.n_accepted >= 1) dt else res.bonus_or_fix_tok;
        sp_counts[tok] += 1;
    }
    var sp_tvd: f64 = 0.0;
    for (0..V) |v| {
        const emp = @as(f64, @floatFromInt(sp_counts[v])) / @as(f64, @floatFromInt(N));
        sp_tvd += 0.5 * @abs(emp - p_exact[v]);
    }
    try std.testing.expect(sp_tvd < 0.015);

    try std.testing.expectEqual(SpeculatorMode.solospec, try parseSpeculatorMode("solospec"));
    try std.testing.expectEqualStrings("solospec", speculatorModeName(.solospec));
    try std.testing.expectEqual(SpeculatorMode.dspine, try parseSpeculatorMode("dspine"));
    try std.testing.expectEqualStrings("dspine", speculatorModeName(.dspine));
    try std.testing.expectEqual(SpeculatorMode.dspine2, try parseSpeculatorMode("dspine2"));
    try std.testing.expectEqualStrings("dspine2", speculatorModeName(.dspine2));
    try std.testing.expectEqual(MtpStepsMode.auto, try parseMtpStepsMode("auto"));
    try std.testing.expectEqual(MtpStepsMode.auto, try parseMtpStepsMode("AUTO"));
    try std.testing.expectEqual(MtpStepsMode.k1, try parseMtpStepsMode("1"));
    try std.testing.expectEqual(MtpStepsMode.k2, try parseMtpStepsMode("2"));
    try std.testing.expectEqual(MtpStepsMode.k3, try parseMtpStepsMode("3"));
    try std.testing.expectError(error.InvalidArgument, parseMtpStepsMode("4"));
    try std.testing.expectError(error.InvalidArgument, parseMtpStepsMode("bogus"));

    // Top-k followed by top-p applies nucleus mass to the renormalized top-k mass.
    var probs_kp = [_]f64{ 0.4, 0.25, 0.15, 0.1, 0.1 };
    var idx_kp: [5]usize = undefined;
    applyTopKTopP(&probs_kp, 2, 0.9, &idx_kp);
    try std.testing.expect(probs_kp[0] > 0.0);
    try std.testing.expect(probs_kp[1] > 0.0);
    try std.testing.expectEqual(@as(f64, 0.0), probs_kp[2]);

    // Non-positive top_p disables nucleus filtering (matches util.sampling.sampleFromLogits).
    var probs_zero = [_]f64{ 0.5, 0.3, 0.2 };
    var idx_zero: [3]usize = undefined;
    applyTopKTopP(&probs_zero, 0, 0.0, &idx_zero);
    try std.testing.expectEqualSlices(f64, &[_]f64{ 0.5, 0.3, 0.2 }, &probs_zero);

    var probs_k_zero = [_]f64{ 0.5, 0.3, 0.2 };
    applyTopKTopP(&probs_k_zero, 2, 0.0, &idx_zero);
    try std.testing.expect(probs_k_zero[0] > 0.0 and probs_k_zero[1] > 0.0);
    try std.testing.expectEqual(@as(f64, 0.0), probs_k_zero[2]);

    // Ties at the top_p cutoff are preserved when top_k == 0 (matching sampleFromLogits threshold filtering).
    var probs_tie = [_]f64{ 0.4, 0.3, 0.3 };
    var idx_tie: [3]usize = undefined;
    applyTopKTopP(&probs_tie, 0, 0.6, &idx_tie);
    try std.testing.expect(probs_tie[0] > 0.0);
    try std.testing.expect(probs_tie[1] > 0.0);
    try std.testing.expectEqual(probs_tie[1], probs_tie[2]);
}

test "spec sparse-MoE medium-batch schedule preserves dense defaults and tapers cleanly" {
    // Dense defaults must remain completely unchanged.
    const dense = AdaptiveSpecSchedule{
        .max_draft = 7,
        .ema_accept = 0.90,
        .initial_ema = 0.90,
    };
    try std.testing.expect(!dense.is_sparse_moe);
    try std.testing.expectEqual(@as(u32, 7), dense.selectK(1));
    try std.testing.expectEqual(@as(u32, 3), dense.selectK(2));
    try std.testing.expectEqual(@as(u32, 2), dense.selectK(3));
    for (4..16) |bs| {
        try std.testing.expectEqual(@as(u32, 0), dense.selectK(@intCast(bs)));
    }

    // Sparse-MoE schedule preserves c<=3 identically, enables k=1..2 for c=4..7
    // when acceptance/cost justifies it, and tapers to 0 at c>=8 or low acceptance.
    var moe = AdaptiveSpecSchedule{
        .max_draft = 7,
        .ema_accept = 0.90,
        .initial_ema = 0.90,
        .is_sparse_moe = true,
        .cooldown_interval = 4,
        .probe_k = 1,
    };
    try std.testing.expectEqual(dense.selectK(1), moe.selectK(1));
    try std.testing.expectEqual(dense.selectK(2), moe.selectK(2));
    try std.testing.expectEqual(dense.selectK(3), moe.selectK(3));
    try std.testing.expectEqual(@as(u32, 0), moe.selectK(0));

    for (4..8) |bs| {
        const k = moe.selectK(@intCast(bs));
        try std.testing.expect(k >= 1 and k <= 2);
    }
    try std.testing.expectEqual(@as(u32, 2), moe.selectK(4));
    try std.testing.expectEqual(@as(u32, 2), moe.selectK(7));

    // Moderate acceptance selects k=1 at c=4..5 and tapers at higher c.
    moe.ema_accept = 0.55;
    try std.testing.expectEqual(@as(u32, 1), moe.selectK(4));
    try std.testing.expectEqual(@as(u32, 1), moe.selectK(5));
    try std.testing.expectEqual(@as(u32, 0), moe.selectK(7));

    // Respects max_draft = 1 cap.
    moe.max_draft = 1;
    moe.ema_accept = 0.90;
    try std.testing.expectEqual(@as(u32, 1), moe.selectK(4));
    moe.max_draft = 7;

    // High batch size (c >= 8) always returns 0.
    moe.ema_accept = 0.99;
    for (8..17) |bs| {
        try std.testing.expectEqual(@as(u32, 0), moe.selectK(@intCast(bs)));
    }

    // Low acceptance tapers to 0 and non-finite EMA returns 0 safely.
    moe.ema_accept = 0.25;
    for (4..8) |bs| {
        try std.testing.expectEqual(@as(u32, 0), moe.selectK(@intCast(bs)));
    }
    moe.ema_accept = std.math.nan(f64);
    try std.testing.expectEqual(@as(u32, 0), moe.selectK(4));

    // cost_model=null keeps heuristic schedule identical; attaching a calibrated
    // StepCostModel transparently routes selectK through adaptive_cost.
    var cost_sched = AdaptiveSpecSchedule{
        .max_draft = 4,
        .ema_accept = 0.80,
        .verify_steps = 16,
    };
    try std.testing.expectEqual(@as(u32, 4), cost_sched.selectK(1));
    cost_sched.cost_model = &adaptive_cost.v620_tp4_mtp_cost;
    cost_sched.cost_min_draft = 2;
    try std.testing.expect(cost_sched.selectK(1) >= 2 and cost_sched.selectK(1) <= 4);
    cost_sched.ema_accept = 0.05;
    // min_tokens=2 floor keeps K>=2 even at low acceptance; setting cost_min_draft=0 allows K=0 stop.
    try std.testing.expectEqual(@as(u32, 2), cost_sched.selectK(1));
    cost_sched.cost_min_draft = 0;
    try std.testing.expectEqual(@as(u32, 0), cost_sched.selectK(1));
    cost_sched.verify_steps = 0;
    try std.testing.expect(cost_sched.selectK(1) >= 1);

    // Cooldown re-probe works in medium-batch sparse-MoE mode too.
    moe.ema_accept = 0.25;
    for (0..3) |_| try std.testing.expectEqual(@as(u32, 0), moe.stepSelectK(5));
    try std.testing.expect(moe.depth0_bypass);
    try std.testing.expectEqual(@as(u32, 1), moe.stepSelectK(5));

    // Monotonicity check: non-increasing in batch_size for fixed alpha, non-decreasing in alpha for fixed batch_size.
    for ([_]f64{ 0.35, 0.50, 0.65, 0.80, 0.95 }) |alpha| {
        moe.ema_accept = alpha;
        var prev_k = moe.selectKSparseMoe(4);
        for (5..10) |bs| {
            const cur_k = moe.selectKSparseMoe(@intCast(bs));
            try std.testing.expect(cur_k <= prev_k);
            prev_k = cur_k;
        }
    }
}

test "fast applyTopKTopP and tryPrepareSparseProbRowFromLogits match exact reference" {
    const alloc = std.testing.allocator;
    const naiveApply = struct {
        fn run(probs: []f64, top_k: u32, top_p: f64, tmp_idx: []usize) void {
            const V = probs.len;
            const use_top_p = (top_p > 0.0 and top_p < 1.0);
            if ((top_k == 0 or top_k >= V) and !use_top_p) return;
            const k_lim: usize = if (top_k > 0 and top_k < V) @intCast(top_k) else V;
            for (0..V) |i| tmp_idx[i] = i;
            const Ctx = struct { p: []const f64 };
            std.mem.sort(usize, tmp_idx[0..V], Ctx{ .p = probs }, struct {
                fn lessThan(ctx: Ctx, a: usize, b: usize) bool {
                    return ctx.p[a] > ctx.p[b];
                }
            }.lessThan);
            var tot_k: f64 = 0.0;
            for (0..k_lim) |i| tot_k += probs[tmp_idx[i]];
            const target_p = top_p * tot_k;
            var keep: usize = 0;
            var cum: f64 = 0.0;
            while (keep < k_lim) {
                cum += probs[tmp_idx[keep]];
                keep += 1;
                if (use_top_p and cum >= target_p) {
                    if (top_k == 0 or top_k >= V or top_k > 1024) {
                        const cutoff_p = probs[tmp_idx[keep - 1]];
                        while (keep < k_lim and probs[tmp_idx[keep]] == cutoff_p) : (keep += 1) {}
                    }
                    break;
                }
            }
            if (keep == 0) keep = 1;
            for (keep..V) |i| probs[tmp_idx[i]] = 0.0;
            var sum: f64 = 0.0;
            for (0..keep) |i| sum += probs[tmp_idx[i]];
            if (sum > 0.0) {
                const inv = 1.0 / sum;
                for (0..keep) |i| probs[tmp_idx[i]] *= inv;
            }
        }
    }.run;

    var prng = std.Random.DefaultPrng.init(0xdead_beef_cafe);
    const r = prng.random();
    const sizes = [_]usize{ 64, 512, 1025, 4096 };
    const temps = [_]f64{ 0.1, 0.7, 1.0, 2.0, 5.0 };
    const top_ps = [_]f64{ 0.0, 0.5, 0.9, 0.95, 0.99, 1.0 };
    const top_ks = [_]u32{ 0, 50, 1500 };

    for (sizes) |V| {
        const logits = try alloc.alloc(f32, V);
        defer alloc.free(logits);
        const work = try alloc.alloc(f32, V);
        defer alloc.free(work);
        const p_fast = try alloc.alloc(f64, V);
        defer alloc.free(p_fast);
        const p_ref = try alloc.alloc(f64, V);
        defer alloc.free(p_ref);
        const idx_fast = try alloc.alloc(usize, V);
        defer alloc.free(idx_fast);
        const idx_ref = try alloc.alloc(usize, V);
        defer alloc.free(idx_ref);

        // Two distributions: peaked LLM-like (hits sparse path) and uniform with ties (hits radix path).
        for (0..2) |dist| {
            for (logits, 0..) |*x, i| {
                if (dist == 0) {
                    x.* = if (i % 733 == 0) 16.0 + r.float(f32) * 3.0 else r.floatNorm(f32) * 2.0;
                } else {
                    x.* = @as(f32, @floatFromInt(i % 17)) * 0.25; // massive exact ties
                }
            }
            if (dist == 0 and V > 10) logits[3] = std.math.nan(f32);
            const mask_opt: ?u32 = if (dist == 0) 0 else null;
            for (temps) |t| {
                for (top_ps) |tp| {
                    for ([_]f32{ 0.0, 30.0 }) |sc| {
                        fillSoftcappedRow(logits, work, sc);
                        if (mask_opt) |mid| work[mid] = -std.math.inf(f32);
                        softmaxTempF64(work, t, p_ref);
                        @memcpy(p_fast, p_ref);

                        for (top_ks) |tk| {
                            const pf = try alloc.alloc(f64, V);
                            defer alloc.free(pf);
                            const pr = try alloc.alloc(f64, V);
                            defer alloc.free(pr);
                            @memcpy(pf, p_fast);
                            @memcpy(pr, p_ref);
                            applyTopKTopP(pf, tk, tp, idx_fast);
                            naiveApply(pr, tk, tp, idx_ref);
                            for (0..V) |vi| {
                                try std.testing.expectApproxEqAbs(pr[vi], pf[vi], 1e-12);
                            }
                        }

                        if (V > 512 and tp > 0.0 and tp < 1.0) {
                            var sp_row: SparseProbRow = .{};
                            if (tryPrepareSparseProbRowFromLogits(logits, sc, t, 0, tp, mask_opt, &sp_row)) {
                                const pr = try alloc.alloc(f64, V);
                                defer alloc.free(pr);
                                @memcpy(pr, p_ref);
                                naiveApply(pr, 0, tp, idx_ref);
                                var nz_ref: usize = 0;
                                for (pr) |pv| {
                                    if (pv > 0.0) nz_ref += 1;
                                }
                                try std.testing.expectEqual(nz_ref, sp_row.len);
                                var sp_sum: f64 = 0.0;
                                for (0..sp_row.len) |si| {
                                    const id = sp_row.ids[si];
                                    const prob = sp_row.probs[si];
                                    sp_sum += prob;
                                    try std.testing.expectApproxEqAbs(pr[id], prob, 1e-12);
                                }
                                try std.testing.expectApproxEqAbs(@as(f64, 1.0), sp_sum, 1e-12);
                            }
                        }
                    }
                }
            }
        }
    }
    // Regression: softcap plateau at tiny temperature must fall back instead of certifying
    // an incomplete sparse nucleus.
    var plateau: [1024]f32 = @splat(-50.0);
    plateau[10] = 300.0;
    plateau[20] = 300.1;
    plateau[30] = 300.2;
    try std.testing.expectEqual(util.sampling.applySoftcap(300.2, 30.0), util.sampling.applySoftcap(300.0, 30.0));
    var sp_plateau: SparseProbRow = .{};
    try std.testing.expect(!tryPrepareSparseProbRowFromLogits(&plateau, 30.0, 1.0e-8, 0, 0.95, null, &sp_plateau));
}

test "AdaptiveSpecSchedule observeRenewal eliminates Jensen and truncation bias" {
    var s = AdaptiveSpecSchedule{ .ema_accept = 0.72, .decay = 0.85, .min_ema = 0.35 };
    // Exact geometric(p=0.2) outcomes truncated at drafted=5 => E[acc]/E[trials] = 0.80,
    // whereas naive E[acc/drafted] = 0.538 and Jensen-biased E[acc/trials] = 0.635.
    const drafted: u32 = 5;
    const probs = [_]f64{ 0.2, 0.16, 0.128, 0.1024, 0.08192, 0.32768 };
    var sum_renewal: f64 = 0.0;
    for (0..400) |step| {
        const u: f64 = @as(f64, @floatFromInt((step * 7) % 25)) / 25.0;
        var cdf: f64 = 0.0;
        var acc: u32 = drafted;
        for (probs, 0..) |p, k| {
            cdf += p;
            if (u < cdf) {
                acc = @intCast(k);
                break;
            }
        }
        s.observeRenewal(acc, drafted);
        if (step >= 300) sum_renewal += s.ema_accept;
    }
    const mean_renewal = sum_renewal / 100.0;
    try std.testing.expect(mean_renewal > 0.75 and mean_renewal < 0.85);
    // Low acceptance enters bypass recovery cleanly when a probe succeeds.
    s.resetWithPrior(0.20);
    s.depth0_bypass = true;
    s.observeRenewal(2, 3);
    try std.testing.expect(!s.depth0_bypass);
    try std.testing.expect(s.ema_accept >= s.min_ema);
    // drafted == 0 is a no-op.
    const before = s.ema_accept;
    s.observeRenewal(0, 0);
    try std.testing.expectEqual(before, s.ema_accept);
}

test "spec sampling edge cases: +inf/-inf/NaN, zero-sum, temp<=0, empty, and deterministic ties" {
    const inf = std.math.inf(f32);
    const nan = std.math.nan(f32);

    // softmaxTempF64: empty slice is a safe no-op.
    var empty_probs: [0]f64 = .{};
    softmaxTempF64(&.{}, 1.0, &empty_probs);

    // softmaxTempF64: +inf concentrates mass on the +inf token(s) instead of index 0.
    const pos_inf_logits = [_]f32{ 1.0, inf, 2.0, inf, -3.0 };
    var p5: [5]f64 = undefined;
    softmaxTempF64(&pos_inf_logits, 0.8, &p5);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), p5[0], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.5), p5[1], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.5), p5[3], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), p5[4], 1e-12);

    // softmaxTempF64: all -inf / NaN falls back cleanly to index 0 with unit mass.
    const deg_logits = [_]f32{ -inf, nan, -inf };
    var p3: [3]f64 = undefined;
    softmaxTempF64(&deg_logits, 1.0, &p3);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), p3[0], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), p3[1], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), p3[2], 1e-12);

    // softmaxTempF64: temp <= 0 or NaN selects greedy lowest-index argmax.
    const tied_logits = [_]f32{ nan, 2.5, 4.0, 4.0, -1.0 };
    softmaxTempF64(&tied_logits, 0.0, &p5);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), p5[2], 1e-12);
    softmaxTempF64(&tied_logits, -0.5, &p5);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), p5[2], 1e-12);
    softmaxTempF64(&tied_logits, std.math.nan(f64), &p5);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), p5[2], 1e-12);

    // sampleCategorical: empty, all-zero, and NaN entries never panic or pick invalid slots.
    var rng: u64 = 12345;
    try std.testing.expectEqual(@as(u32, 0), sampleCategorical(&.{}, &rng));
    try std.testing.expectEqual(@as(u32, 0), sampleCategorical(&.{ 0.0, 0.0, 0.0 }, &rng));
    try std.testing.expectEqual(@as(u32, 0), sampleCategorical(&.{ std.math.nan(f64), 0.0, -1.0 }, &rng));
    try std.testing.expectEqual(@as(u32, 1), sampleCategorical(&.{ std.math.nan(f64), 1.0, 0.0 }, &rng));

    // applyTopKTopP: exact ties keep lowest indices deterministically.
    var tie_probs = [_]f64{ 0.2, 0.2, 0.2, 0.2, 0.2 };
    var tmp_idx: [5]usize = undefined;
    applyTopKTopP(&tie_probs, 2, 1.0, &tmp_idx);
    try std.testing.expectApproxEqAbs(@as(f64, 0.5), tie_probs[0], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.5), tie_probs[1], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), tie_probs[2], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), tie_probs[3], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), tie_probs[4], 1e-12);
}

test "adaptive_cost shrinking properties and bounded FSM invariants" {
    const fc = util.fsm_check;
    const Input = struct {
        p1: f64,
        pr: f64,
        num_reqs: u32,
        cap: u32,
        min_tokens: u32,
        may_stop: bool,
    };
    const gen = struct {
        fn f(rng: *fc.Rng) Input {
            return .{
                .p1 = rng.nextF64Unit(),
                .pr = rng.nextF64Unit(),
                .num_reqs = @intCast(rng.rangeUsize(8) + 1),
                .cap = @intCast(rng.rangeUsize(12) + 1),
                .min_tokens = @intCast(rng.rangeUsize(5)),
                .may_stop = rng.nextBool(),
            };
        }
    }.f;
    const shrink = struct {
        fn f(x: Input, attempt: usize) ?Input {
            return switch (attempt) {
                0 => if (fc.shrinkU32Toward(x.min_tokens, 0, 0)) |v| .{ .p1 = x.p1, .pr = x.pr, .num_reqs = x.num_reqs, .cap = x.cap, .min_tokens = v, .may_stop = x.may_stop } else null,
                1 => if (fc.shrinkU32Toward(x.cap, 1, 0)) |v| .{ .p1 = x.p1, .pr = x.pr, .num_reqs = x.num_reqs, .cap = v, .min_tokens = x.min_tokens, .may_stop = x.may_stop } else null,
                2 => if (fc.shrinkF64TowardZero(x.p1, 1)) |v| .{ .p1 = v, .pr = x.pr, .num_reqs = x.num_reqs, .cap = x.cap, .min_tokens = x.min_tokens, .may_stop = x.may_stop } else null,
                else => null,
            };
        }
    }.f;
    const prop = struct {
        fn f(x: Input) bool {
            // expectedTokens is finite and non-decreasing in k.
            var prev = adaptive_cost.expectedTokens(x.p1, x.pr, 0);
            if (!std.math.isFinite(prev) or prev < 1.0) return false;
            for (1..x.cap + 1) |k| {
                const cur = adaptive_cost.expectedTokens(x.p1, x.pr, @intCast(k));
                if (!std.math.isFinite(cur) or cur + 1e-12 < prev) return false;
                prev = cur;
            }
            const ests = [_]adaptive_cost.AcceptanceEstimate{.{ .first = x.p1, .rest = x.pr }};
            const chosen = adaptive_cost.selectBestKFromEstimates(
                &adaptive_cost.v620_tp4_mtp_cost,
                x.num_reqs,
                x.cap,
                &ests,
                x.may_stop,
                .{ .min_tokens = x.min_tokens },
            );
            if (chosen > x.cap) return false;
            const floor = @min(x.min_tokens, x.cap);
            if (floor > 0 and chosen < floor) return false;
            return true;
        }
    }.f;

    const res = fc.forAllShrink(Input, 0xAC05_7001, 512, 64, gen, shrink, prop);
    try std.testing.expect(res == .passed);

    // Bounded FSM over AdaptiveSpecTokens(2) verifying acceptance bounds and min_tokens=2 floor.
    const State = struct {
        obs_r0: u8,
        acc_r0: u8,
        obs_r1: u8,
        acc_r1: u8,
    };
    const Action = enum { r0_miss, r0_hit, r1_miss, r1_hit, forget_r0 };
    const acts = [_]Action{ .r0_miss, .r0_hit, .r1_miss, .r1_hit, .forget_r0 };
    const step = struct {
        fn f(s: State, a: Action) ?State {
            var n = s;
            switch (a) {
                .r0_miss => if (n.obs_r0 < 3) {
                    n.obs_r0 += 1;
                } else return null,
                .r0_hit => if (n.obs_r0 < 3) {
                    n.obs_r0 += 1;
                    n.acc_r0 += 1;
                } else return null,
                .r1_miss => if (n.obs_r1 < 3) {
                    n.obs_r1 += 1;
                } else return null,
                .r1_hit => if (n.obs_r1 < 3) {
                    n.obs_r1 += 1;
                    n.acc_r1 += 1;
                } else return null,
                .forget_r0 => if (n.obs_r0 > 0) {
                    n.obs_r0 = 0;
                    n.acc_r0 = 0;
                } else return null,
            }
            return n;
        }
    }.f;
    const inv = struct {
        fn f(s: State) bool {
            var ctrl: adaptive_cost.AdaptiveSpecTokens(2) = .{
                .cost = &adaptive_cost.v620_tp4_mtp_cost,
                .min_tokens = 2,
            };
            for (0..s.obs_r0) |i| ctrl.observe(10, 4, if (i < s.acc_r0) 4 else 0);
            for (0..s.obs_r1) |i| ctrl.observe(20, 4, if (i < s.acc_r1) 4 else 0);
            const a0 = ctrl.acceptance(10);
            const a1 = ctrl.acceptance(20);
            if (!std.math.isFinite(a0.first) or a0.first < 0.0 or a0.first > 1.0) return false;
            if (!std.math.isFinite(a0.rest) or a0.rest < 0.0 or a0.rest > 1.0) return false;
            if (!std.math.isFinite(a1.first) or a1.first < 0.0 or a1.first > 1.0) return false;
            if (!std.math.isFinite(a1.rest) or a1.rest < 0.0 or a1.rest > 1.0) return false;
            const k = ctrl.choose(&.{ 10, 20 }, 4);
            return k >= 2 and k <= 4;
        }
    }.f;

    var bfs = try fc.exploreBfs(State, Action, std.testing.allocator, .{ .obs_r0 = 0, .acc_r0 = 0, .obs_r1 = 0, .acc_r1 = 0 }, &acts, step, inv, .{ .max_states = 512, .max_depth = 12 });
    defer bfs.deinit(std.testing.allocator);
    try std.testing.expect(bfs == .ok);
    try std.testing.expect(bfs.ok.visited_states >= 50);
}

test {
    _ = suffix_recycle;
    _ = litetree;
    _ = driver;
}
